// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: getting a draw's pipeline: prepared by the workers, found in the cache, or
// compiled (on this thread or in the background, with the compile time measured), and the shader
// modules. Split out of pipeline_cache.cpp (2026-10-26).

#include <algorithm>
#include "shim/bb_env.h"
#include <atomic>
#include <bit>
#include <chrono>
#include <xxhash.h>
#include <condition_variable>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <fstream>
#include <thread>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include "bbport_sections.h"
#include "bbport_toggles.h"
#include "buffers/buffer_cache.h"
#include "common/hash.h"
#include "common/scope_exit.h"
#include "render/compile_log.h"
#include "common/io_file.h"
#include "common/path_util.h"
#include "common/serdes.h"
#include "common/thread.h"
#include "core/emulator_settings.h"
#include "cp/command_processor.h"
#include "game_profile.h"
#include "gcn/decoder.h"
#include "bbport_free_check.h"
#include "render/gcn_to_vk.h"
#include "render/blob_store.h"
#include "render/pipeline_cache.h"
#include "bbport_settings.h"
#include "render/pipeline_store.h"
#include "render/scheduler.h"
#include "render/shader_capture.h"
#include "render/shader_v2.h"
#include "render/shader_v2_shadow.h"
#include "render/vk_draw_prep.h"
#include "shader/backend/spirv/emit_spirv.h"
#include "shader/info.h"
#include "shader/runtime_info.h"
#include "shader/v2/spirv/spirv.h"
#include "upscale/motion_history.h"
#include "vulkan/instance.h"
#include "vulkan/shader_module.h"
#include "render/pipeline_cache_internal.h"

namespace Vulkan {

namespace {
void AddCompileTime(std::chrono::steady_clock::time_point start) {
    g_bb_compile_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - start)
                               .count());
}

/// bbport (macOS): how long a draw that needs its new pipeline at once (a full-screen pass, a
/// one-time render) waits for it, BB_SYNC_PIPELINE_WAIT_MS; past that it goes without it until
/// the pipeline is done (compiled in the background meanwhile). Metal's compiler service
/// sometimes takes many seconds for one pipeline (a 23 s freeze for two). -1: waits as long as
/// it takes (the default off macOS).
int SyncWaitMs() {
    static const int value = [] {
        if (const char* env = bb_env("BB_SYNC_PIPELINE_WAIT_MS"); env && *env) {
            return std::max(-1, std::atoi(env));
        }
#ifdef __APPLE__
        return 250;
#else
        return -1;
#endif
    }();
    return value;
}

/// bbport (macOS): a compile of 250 ms or more, named in the log (the same pipelines run after
/// run would mean the driver's caches do not keep them).
void NoteSlowCompile([[maybe_unused]] const char* what,
                     [[maybe_unused]] const GraphicsPipelineKey* key, [[maybe_unused]] u64 hash,
                     [[maybe_unused]] std::chrono::steady_clock::time_point start) {
#ifdef __APPLE__
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count();
    if (ms < 250.0) {
        return;
    }
    if (key) {
        std::printf("GPU: slow pipeline compile, %.0f ms: %s %#llx (stages %#llx %#llx %#llx "
                    "%#llx %#llx)\n",
                    ms, what, (unsigned long long)hash,
                    (unsigned long long)key->stage_hashes[0], (unsigned long long)key->stage_hashes[1],
                    (unsigned long long)key->stage_hashes[2], (unsigned long long)key->stage_hashes[3],
                    (unsigned long long)key->stage_hashes[4]);
    } else {
        std::printf("GPU: slow pipeline compile, %.0f ms: %s %#llx\n", ms, what,
                    (unsigned long long)hash);
    }
#endif
}

/// BB_COMPILE_TRACE=1: every shader and pipeline compiled during the session is printed.
bool CompileTrace() {
    static const bool on = bb_env_on("BB_COMPILE_TRACE");
    return on;
}

struct CompileTimer {
    BbCompileLog::Kind kind;
    u64 hash;
    u8 stage = 0;
    u16 permutation = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~CompileTimer() {
        AddCompileTime(start);
        BbCompileLog::Record(kind, hash, start, stage, permutation);
        ++g_bb_compiles;
        g_bb_compiles_total.fetch_add(1, std::memory_order_relaxed);
    }
};

/// The render target a draw goes to: its first color buffer written, else its depth buffer,
/// else 0.
u64 DrawTarget(const Gcn::Regs& regs) {
    if (regs.color_control.mode != Gcn::ColorControl::OperationMode::Disable) {
        for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
            if (regs.color_buffers[cb] && regs.color_target_mask.GetMask(cb)) {
                return regs.color_buffers[cb].Address();
            }
        }
    }
    return regs.depth_buffer.DepthValid() ? regs.depth_buffer.DepthAddress() : 0;
}
} // namespace

const GraphicsPipeline* PipelineCache::TryPreparedPipeline(const PreparedDraw& prepared) {
    BB_SECTION(APrepared);
    if (prepared.state.load(std::memory_order_acquire) != PreparedDraw::Ready ||
        prepared.reg_checksum != liverpool->gfx_reg_checksum) {
        return nullptr;
    }
    // Same registers; the stage programs and their flattened user data (which also covers
    // everything read from guest memory for the specialization) must match as well. This is
    // the per-stage work GetProgram does on the regular path.
    const auto& regs = liverpool->regs;
    for (u32 i = 0; i < prepared.num_stages; ++i) {
        const auto& stage = prepared.stages[i];
        const auto* pgm = regs.ProgramForStage(static_cast<u32>(stage.hw_stage));
        if (pgm && pgm->Address<u32*>() && program_write_sync) {
            program_write_sync(pgm->template Address<VAddr>(), 256);
        }
        if (!pgm || !pgm->Address<u32*>() || !Gcn::DirectBinaryInfo(pgm->Address<u32*>())) {
            return nullptr; // not a program: the regular path skips the draw
        }
        const auto params = Gcn::GetParams(*pgm);
        if (params.hash != stage.hash) {
            return nullptr;
        }
        auto& info = const_cast<Program*>(stage.program)->info;
        info.pgm_base = params.Base();
        info.user_data = params.user_data;
        info.RefreshFlatBuf();
        if (info.pgm_base != stage.pgm_base || info.flattened_ud_buf.size() != stage.flat_size ||
            std::memcmp(info.flattened_ud_buf.data(), stage.flat,
                        stage.flat_size * sizeof(u32)) != 0) {
            return nullptr;
        }
    }
    const auto it = graphics_pipelines.find(prepared.key);
    // A pipeline the driver rejected has no handle: no pipeline, the draw is skipped (332a775).
    return it != graphics_pipelines.end() && it->second && it->second->Handle()
               ? it->second.get()
               : nullptr;
}

void PipelineCache::NoteDrawTarget(const Gcn::Regs& regs) {
    const u32 frame = BbStats::frame_number.load(std::memory_order_relaxed);
    const u64 target = DrawTarget(regs);
    if (target == 0 || (target == last_target && frame == last_target_frame)) {
        return;
    }
    last_target = target;
    last_target_frame = frame;
    auto& streak = target_streaks[target];
    if (streak.last_frame != frame) {
        streak.frames = streak.last_frame + 1 == frame ? streak.frames + 1 : 1;
        streak.last_frame = frame;
    }
}

const GraphicsPipeline* PipelineCache::GetGraphicsPipeline(const DrawIndirectParams params,
                                                           const PreparedDraw* prepared,
                                                           bool indirect) {
    BB_SECTION(APipeline);
    PollShaderImport();
    used_prepared = nullptr;
    NoteDrawTarget(liverpool->regs);
    if (prepared) {
        // The workers apply the same v2 pair gate to the modules they can see, so their key
        // carries v2_stages when the pipeline it names was built that way.
        if (const auto* pipeline = TryPreparedPipeline(*prepared)) {
            used_prepared = prepared;
            return pipeline;
        }
    }
    // The previous draw's selection while it holds (pipeline_select_fast.cpp); BB_PIPELINE_MEMO=2
    // makes the full one too and compares. The verify path's forced old selection must not take
    // a remembered v2 pipeline.
    const bool remember =
        select_regs && !indirect && !ShaderV2::OldSelectionForced();
    sel.draw_indirect_params = params;
    const GraphicsPipeline* fast = remember ? TryRememberedSelection() : nullptr;
    if (fast && RegsState::Mode() != 2) {
        return fast;
    }
    sel.draw_indirect_params = params;
    if (!RefreshGraphicsKey(sel)) {
        if (fast) {
            ++remembered_mismatches;
        }
        return nullptr;
    }
    if (const auto found = graphics_pipelines.find(sel.graphics_key);
        found != graphics_pipelines.end()) {
        // A pipeline the driver rejected has no handle: no pipeline, the draw is skipped. It
        // stays in the map, so the same key is not compiled again (332a775).
        if (!found->second || !found->second->Handle()) {
            return nullptr;
        }
        if (fast && fast != found->second.get() && remembered_mismatches++ < 16) {
            std::printf("Pipeline selection check: remembered %p, full selection %p\n",
                        (const void*)fast, (const void*)found->second.get());
        }
        if (remember) {
            RememberSelection(found->second.get());
        }
        return found->second.get();
    }
    const bool skippable = AsyncSkippable(sel, indirect);
    if (const auto pending = pending_graphics.find(sel.graphics_key);
        pending != pending_graphics.end()) {
        const std::shared_ptr<PendingPipeline> job = pending->second;
        // An imported pipeline still in the compiler's queue: created here, now.
        if (job->make && !job->started.exchange(true)) {
            const auto start = std::chrono::steady_clock::now();
            std::unique_ptr<GraphicsPipeline> made;
            try {
                made = job->make();
            } catch (const std::exception&) {
                // compiled the usual way below
            }
            AddCompileTime(start);
            std::scoped_lock lk{job->mutex};
            job->pipeline = std::move(made);
            job->done = true;
        }
        {
            std::unique_lock lk{job->mutex};
            if (!job->done) {
                // bbport (macOS): a draw that gave up before and is redrawn every frame goes
                // without it; one-time renders and loading screens still wait for it.
                const int wait_ms = SyncWaitMs();
                const bool bounded = wait_ms >= 0 && redrawn_every_frame;
                if (skippable || (job->gave_up && bounded)) {
                    ++async_skipped;
                    return nullptr; // drawn from the frame its pipeline is ready
                }
                // A pass that is not drawn every frame needs it now: the wait is compile time.
                const auto start = std::chrono::steady_clock::now();
                if (bounded) {
                    if (!job->cv.wait_for(lk, std::chrono::milliseconds(wait_ms),
                                          [&] { return job->done; })) {
                        job->gave_up = true;
                        AddCompileTime(start);
                        ++async_gave_up;
                        return nullptr;
                    }
                } else {
                    job->cv.wait(lk, [&] { return job->done; });
                }
                AddCompileTime(start);
                ++async_waited;
            }
        }
        pending_graphics.erase(sel.graphics_key);
        // An imported pipeline the driver rejected is compiled the usual way below.
        if (job->pipeline || !job->saved) {
            return FinishPipeline(sel.graphics_key, *job);
        }
    }
    if (skippable) {
        return CompileInBackground(sel);
    }
    if (const int wait_ms = SyncWaitMs(); wait_ms >= 0 && redrawn_every_frame) {
        // bbport (macOS): a full-screen or indirect draw to a target drawn every frame: compiled
        // in the background, waited for at most wait_ms (a frame without it is drawn again next
        // frame). One-time renders and loading screens still wait as long as it takes.
        const auto key = sel.graphics_key;
        CompileInBackground(sel, true);
        const std::shared_ptr<PendingPipeline> job = pending_graphics.find(key)->second;
        const auto start = std::chrono::steady_clock::now();
        {
            std::unique_lock lk{job->mutex};
            if (!job->cv.wait_for(lk, std::chrono::milliseconds(wait_ms),
                                  [&] { return job->done; })) {
                job->gave_up = true;
                AddCompileTime(start);
                ++async_gave_up;
                std::printf("GPU: pipeline %#llx needed at once not compiled after %d ms: drawn "
                            "without it until it is (BB_SYNC_PIPELINE_WAIT_MS)\n",
                            (unsigned long long)std::hash<GraphicsPipelineKey>{}(key), wait_ms);
                return nullptr;
            }
        }
        AddCompileTime(start);
        ++async_waited;
        pending_graphics.erase(key);
        return FinishPipeline(key, *job);
    }

    const auto pipeline_hash = std::hash<GraphicsPipelineKey>{}(sel.graphics_key);
    LOG_INFO(Render_Vulkan, "Compiling graphics pipeline {:#x}", pipeline_hash);
    if (CompileTrace()) std::printf("Compile: graphics pipeline %#llx\n", (unsigned long long)pipeline_hash);
    CompileTimer timer{BbCompileLog::Kind::Graphics, pipeline_hash};
    GraphicsPipeline::SerializationSupport sdata{};
    // The old permutations behind the v2 stages: the preload restores their Program::info.
    sdata.v2_backing = sel.v2_backing;
    auto& slot = graphics_pipelines[sel.graphics_key];
    slot = std::make_unique<GraphicsPipeline>(instance, scheduler, desc_heap, profile,
                                              sel.graphics_key, *pipeline_cache, sel.infos,
                                              sel.runtime_infos, sel.fetch_shader, sel.modules,
                                              sdata, false, sel.v2_descriptors);
    NoteSlowCompile("graphics", &sel.graphics_key, pipeline_hash, timer.start);
    // Only a pipeline the driver made goes into the persistent cache: preloading a rejected key
    // would reject it again and discard the whole shader cache (332a775, e8e14a3).
    if (slot && slot->Handle()) {
        PipelineStore::SaveGraphics(sel.graphics_key, pipeline_hash, sdata);
    } else {
        return nullptr; // kept in the map, so the draw is skipped at once from now on
    }
    sel.fetch_shader.reset();
    return slot.get();
}

void PipelineCache::QueuePreloaded(std::vector<PreloadJob>& jobs) {
    if (!preload_compiler) {
        // One thread is left to the game.
        const u32 threads = std::clamp(std::thread::hardware_concurrency(), 2u, 9u) - 1;
        preload_compiler = std::make_unique<PipelineCompiler>(threads);
    }
    preload_start = std::chrono::steady_clock::now();
    for (auto& [key, make] : jobs) {
        if (graphics_pipelines.contains(key) || pending_graphics.contains(key)) {
            continue;
        }
        auto job = std::make_shared<PendingPipeline>();
        job->saved = true;
        job->make = std::move(make);
        pending_graphics.emplace(key, job);
        ++preload_total;
        g_bb_background_pipelines_total.fetch_add(1, std::memory_order_relaxed);
        preload_compiler->Submit([this, job] {
            SCOPE_EXIT {
                g_bb_background_pipelines_done.fetch_add(1, std::memory_order_relaxed);
            };
            if (!job->started.exchange(true)) {
                std::unique_ptr<GraphicsPipeline> pipeline;
                try {
                    pipeline = job->make();
                } catch (const std::exception&) {
                    // compiled again when the game asks for it
                }
                std::scoped_lock lk{job->mutex};
                job->pipeline = std::move(pipeline);
                job->done = true;
                job->cv.notify_all();
            }
            if (preload_done.fetch_add(1) + 1 == preload_total) {
                std::printf("Pipeline cache: %u preloaded pipelines created in the background in "
                            "%.0f ms\n",
                            preload_total,
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - preload_start)
                                .count());
            }
        });
    }
}

const GraphicsPipeline* PipelineCache::CompileInBackground(const PipelineSelection& selection,
                                                           bool urgent) {
    auto job = std::make_shared<PendingPipeline>();
    pending_graphics.emplace(selection.graphics_key, job);
    ++async_started;
    ++g_bb_compiles;
    g_bb_compiles_total.fetch_add(1, std::memory_order_relaxed);
    Compiler().Submit([this, job, key = selection.graphics_key, infos = selection.infos,
                      runtime_infos = selection.runtime_infos, fetch = selection.fetch_shader,
                      modules = selection.modules,
                      v2_descriptors = selection.v2_descriptors,
                      v2_backing = selection.v2_backing]() mutable {
        const auto start = std::chrono::steady_clock::now();
        GraphicsPipeline::SerializationSupport sdata{};
        sdata.v2_backing = v2_backing;
        auto pipeline = std::make_unique<GraphicsPipeline>(
            instance, scheduler, desc_heap, profile, key, *pipeline_cache, infos, runtime_infos,
            fetch, modules, sdata, false, v2_descriptors);
        BbCompileLog::Record(BbCompileLog::Kind::Background, std::hash<GraphicsPipelineKey>{}(key),
                             start);
        NoteSlowCompile("graphics (background)", &key, std::hash<GraphicsPipelineKey>{}(key),
                        start);
        std::scoped_lock lk{job->mutex};
        job->pipeline = std::move(pipeline);
        job->sdata = std::move(sdata);
        job->done = true;
        job->cv.notify_all();
    }, urgent);
    sel.fetch_shader.reset();
    return nullptr;
}

const GraphicsPipeline* PipelineCache::FinishPipeline(const GraphicsPipelineKey& key,
                                                      PendingPipeline& job) {
    if (!job.saved && job.pipeline && job.pipeline->Handle()) {
        PipelineStore::SaveGraphics(key, std::hash<GraphicsPipelineKey>{}(key), job.sdata);
    }
    auto& slot = graphics_pipelines[key];
    if (!job.pipeline && slot) {
        // The job produced nothing: the pipeline the game made meanwhile stays.
        return slot->Handle() ? slot.get() : nullptr;
    }
    if (slot && slot.get() != job.pipeline.get()) {
        // Replaced: remembered selections may name the old pipeline.
        ForgetRemembered();
    }
    slot = std::move(job.pipeline);
    // 332a775: a driver-rejected pipeline has no handle; the cache returns none and the draw is
    // skipped. The empty slot stays, so the key is not compiled again.
    return slot && slot->Handle() ? slot.get() : nullptr;
}

bool PipelineCache::AsyncSkippable(const PipelineSelection& selection, bool indirect) {
    // Only a pass drawn every frame may go without a draw for a frame or two (its render target
    // drawn to in each of the last frames, below). A one-time render compiles at once, as during
    // loading screens (a frame of fewer than 300 draws before this one). The pipeline must not
    // depend on the draw's vertex buffers (VK_EXT_vertex_input_dynamic_state). A size rule (the
    // scene's, the output's) missed most passes: many set a 16384 scissor.
    static const bool enabled = !bb_env_off("BB_ASYNC_PIPELINES");
    redrawn_every_frame = false;
    if (!enabled || !instance.IsVertexInputDynamicState() || !selection.regs) {
        return false;
    }
    const u32 frame = BbStats::frame_number.load(std::memory_order_relaxed);
    const u64 draws = BbStats::draws.load(std::memory_order_relaxed);
    if (frame != stats_frame) {
        last_frame_draws = draws - frame_start_draws;
        frame_start_draws = draws;
        stats_frame = frame;
        const u32 second = BbStats::coarse_second.load(std::memory_order_relaxed);
        if (async_started != 0 && second - stats_printed >= 5) {
            stats_printed = second;
#ifdef __APPLE__
            std::printf("GPU: %llu pipelines compiled in the background, %llu draws went without "
                        "theirs meanwhile, %llu waited for one, %llu gave up waiting\n",
                        (unsigned long long)async_started, (unsigned long long)async_skipped,
                        (unsigned long long)async_waited, (unsigned long long)async_gave_up);
#else
            std::printf("GPU: %llu pipelines compiled in the background, %llu draws went without "
                        "theirs meanwhile, %llu waited for one\n",
                        (unsigned long long)async_started, (unsigned long long)async_skipped,
                        (unsigned long long)async_waited);
#endif
            async_started = async_skipped = async_waited = async_gave_up = 0;
        }
    }
    if (last_frame_draws < 300) {
        return false;
    }
    constexpr u32 PerFrameStreak = 8;
    const u64 target = DrawTarget(*selection.regs);
    const auto streak = target_streaks.find(target);
    const bool per_frame =
        target != 0 && streak != target_streaks.end() && streak->second.frames >= PerFrameStreak;
    redrawn_every_frame = per_frame;
    // A full-screen pass (one triangle or quad: lighting, fog, post-processing) waits for its
    // pipeline: going without one for a frame left whole frames grey. So does an indirect draw
    // (its size unknown here). What may go without is geometry, which shows a frame later.
    constexpr u32 FullScreenIndices = 12;
    if (indirect || selection.regs->num_indices <= FullScreenIndices) {
        return false;
    }
    // A pass drawn every frame: its render target drawn to in each of the last 8 frames (the
    // scene, the output, shadow maps, half-size and depth-only passes alike). A one-time render
    // (a face baked for a character, a texture made once) goes to a target new or used now and
    // then: compiled at once.
    return per_frame;
}

const ComputePipeline* PipelineCache::GetComputePipeline() {
    if (!RefreshComputeKey()) {
        return nullptr;
    }
    const auto [it, is_new] = compute_pipelines.try_emplace(compute_key);
    if (is_new) {
        LOG_INFO(Render_Vulkan, "Compiling compute pipeline {:#x}",
                 std::hash<ComputePipelineKey>{}(compute_key));
        if (CompileTrace()) std::printf("Compile: compute pipeline %#llx\n", (unsigned long long)std::hash<ComputePipelineKey>{}(compute_key));
        CompileTimer timer{BbCompileLog::Kind::Compute, std::hash<ComputePipelineKey>{}(compute_key)};
        ComputePipeline::SerializationSupport sdata{};
        const auto* v2_descriptors = sel.v2_descriptors[u32(Shader::SwStage::Compute)];
        it.value() = std::make_unique<ComputePipeline>(instance, scheduler, desc_heap, profile,
                                                       *pipeline_cache, compute_key, *sel.infos[0],
                                                       sel.modules[0], sdata, false,
                                                       v2_descriptors);
        NoteSlowCompile("compute", nullptr, std::hash<ComputePipelineKey>{}(compute_key),
                        timer.start);
        // v2 modules live in memory only (like the draw ones): a stored pipeline would be rebuilt
        // from the driver cache with the backend's layout and no v2 module.
        if (v2_descriptors == nullptr) {
            PipelineStore::SaveCompute(compute_key, sdata);
        }
    }
    return it->second.get();
}

void PipelineCache::CompileV2Module(const Shader::Info& info, std::span<const u32> code,
                                    u64 stage_state,
                                    const GcnV2::Spirv::VertexStageInfo* vertex,
                                    const GcnV2::Spirv::FragmentStageInfo* fragment) {
    if (!ShaderV2::Enabled() || code.empty()) {
        return;
    }
    // Only the plain vertex and fragment stages of a Vs draw: the same hardware stages serve as
    // the copy shader or a tessellation evaluation program in the other configurations.
    if (info.sw_stage != Shader::SwStage::Vertex &&
        info.sw_stage != Shader::SwStage::Fragment) {
        return;
    }
    if (info.sw_stage == Shader::SwStage::Vertex && vertex == nullptr) {
        return; // no draw state: a vertex module without the fetch/prologue would not be one
    }
    if (info.sw_stage == Shader::SwStage::Fragment && fragment == nullptr) {
        return; // no SPI state: the entry VGPRs and VINTRP locations would be guesses
    }
    // The key names the module on disk too: the stage hash (program, stage, draw state) plus
    // the v2 module version (PipelineStore::ShaderV2ModuleKey).
    const u64 key = PipelineStore::ShaderV2ModuleKey(
        ShaderV2::StageHash(info.pgm_hash, u32(info.sw_stage), stage_state));
    if (!v2_checked.insert(key).second) {
        return;
    }
    auto generated = ShaderV2::Generate(info, code, ShaderV2::UserDataBinding(u32(info.sw_stage)),
                                        vertex, fragment, profile.needs_buffer_offsets);
    if (!generated.ok) {
        // The same reason per draw, for the pair summary: the module is compiled once per key.
        ShaderV2::NoteModuleRefusal(key, generated.reason);
        // Why the allowlist run took no program: one line per (program, stage, draw state),
        // bounded.
        static std::mutex reason_mutex;
        static std::unordered_set<u64> logged;
        std::scoped_lock lock{reason_mutex};
        if (logged.size() < 64 && logged.insert(key).second) {
            std::printf("V2 off: program %016llx stage %u: %s\n",
                        static_cast<unsigned long long>(info.pgm_hash),
                        static_cast<unsigned>(info.hw_stage), generated.reason.c_str());
        }
        return; // ShaderV2 counted the refusal
    }
    // BB_SHADER_V2_SPIRV_DUMP=<dir>: every generated module as a .spv file for spirv-dis.
    static const char* spirv_dump_dir = bb_env("BB_SHADER_V2_SPIRV_DUMP");
    if (spirv_dump_dir != nullptr && !generated.spirv.empty()) {
        const std::string path = fmt::format("{}/v2_{:016x}_{}.spv", spirv_dump_dir,
                                             u64(info.pgm_hash), u32(info.sw_stage));
        if (FILE* file = std::fopen(path.c_str(), "wb")) {
            std::fwrite(generated.spirv.data(), sizeof(u32), generated.spirv.size(), file);
            std::fclose(file);
        }
    }
    const vk::Device device = instance.GetDevice();
    const vk::ShaderModule module = CompileSPV(generated.spirv, device);
    SetObjectName(device, module,
                  fmt::format("{}_v2", GetShaderName(info.hw_stage, info.pgm_hash)));
    // Kept for the next start; a write failure leaves the translator to run again, not the game.
    PipelineStore::SaveShaderV2Module(info, u32(info.sw_stage), stage_state,
                                      std::move(generated.spirv), generated.descriptors,
                                      generated.interp);
    std::unique_lock lk{v2_mutex};
    v2_modules.emplace(key, V2ProgramModule{module, std::move(generated.descriptors),
                                            generated.interp});
}

const V2ProgramModule* PipelineCache::FindV2ModuleByKey(u64 key) const {
    std::shared_lock lk{v2_mutex};
    const auto it = v2_modules.find(key);
    return it != v2_modules.end() ? &it->second : nullptr;
}

void PipelineCache::TryV2Stages(PipelineSelection& selection) {
    auto& key = selection.graphics_key;
    key.v2_stages = 0;
    selection.v2_descriptors.fill(nullptr);
    selection.v2_backing = {};
    if (!ShaderV2::Enabled() || ShaderV2::OldSelectionForced() || !selection.regs) {
        return;
    }
    // Draw-preparation workers run the same gate so a prepared pipeline key names the v2
    // stages; they never translate a module (the GPU thread owns v2_modules' inserts and the
    // statistics), so they only see the modules already in the cache.
    const bool worker = selection.worker != nullptr;
    // What the stage's selection hash was before the v2 modules replaced it: the preload needs
    // the old Program::info behind each v2 stage.
    const auto old_hashes = key.stage_hashes;
    const auto& regs = *selection.regs;
    const auto* vs = selection.infos[u32(Shader::SwStage::Vertex)];
    const auto* fs = selection.infos[u32(Shader::SwStage::Fragment)];
    if (regs.stage_enable.raw != Gcn::ShaderStageEnable::VgtStages::Vs) {
        // The v2 modules implement the plain vertex and fragment stages only: in the other
        // configurations the vertex program runs as an export/local shader next to its geometry,
        // hull or tessellation stages. Counted per pair and mode so the class is not silently
        // left out of the deny reasons.
        if (!worker) {
            const std::string reason =
                fmt::format("stage_mode_{:02x}", u32(regs.stage_enable.raw));
            ShaderV2::NotePairDraw(vs != nullptr ? vs->pgm_hash : 0,
                                   fs != nullptr ? fs->pgm_hash : 0, reason);
        }
        return;
    }
    if (vs == nullptr) {
        const std::string reason = fs == nullptr ? "missing_stage_both" : "missing_stage_vs";
        if (!worker) {
            ShaderV2::NotePair(false, reason);
            ShaderV2::NotePairDraw(0, fs != nullptr ? fs->pgm_hash : 0, reason);
        }
        return;
    }
    // The vertex module depends on the fetch shader and the old prologue/epilogue registers:
    // build that state first. Without it there is no equivalent module, so the VS stays old and
    // the refusal is counted (the fragment stage can still go through v2 alone).
    std::string vs_reason;
    GcnV2::Spirv::VertexStageInfo vs_state{};
    u64 vs_state_hash = 0;
    const bool vs_state_ok = ShaderV2::BuildVertexStageInfo(
        *vs, selection.runtime_infos[u32(Shader::SwStage::Vertex)], profile,
        regs.vs_output_control, vs_state, vs_reason);
    if (!vs_state_ok) {
        // A copy: the pair detail below names the reason for a not_generated draw.
        if (!worker) {
            ShaderV2::NoteRefusal(vs_reason);
        }
    } else {
        // The v2 module adds PushData::buf_offsets only when the device needs them; the key
        // must not hand a module built without them to a device that does.
        vs_state_hash = ShaderV2::VertexStageHash(vs_state) ^
                        (profile.needs_buffer_offsets ? (1ull << 63) : 0);
    }
    if (fs == nullptr) {
        // A draw with no fragment program: the old pipeline has no fragment stage either, and a
        // v2 vertex module alone can drive the same depth-only pass. The absent stage is the old
        // one (nothing is bound), so only the vertex module's own state is paired.
        const auto refuse_vertex = [&](std::string reason) {
            if (worker) {
                return;
            }
            ShaderV2::NotePair(false, reason);
            ShaderV2::NotePairDraw(vs->pgm_hash, 0, std::move(reason));
        };
        // The draw must actually write fragment depth: `UpdateDepthStencilState` enables the
        // write only when the depth test is on and the pass does not clear the target. A
        // stencil-only or clearing draw would leave both verify scratch targets at the clear
        // value, so binding the vertex module would be unproven; it stays on the old path.
        if (key.z_format == Gcn::DepthBuffer::ZFormat::Invalid ||
            !regs.depth_control.depth_enable || !regs.depth_control.depth_write_enable ||
            regs.depth_render_control.depth_clear_enable) {
            refuse_vertex("missing_ps_no_depth_write");
            return;
        }
        if (!vs_state_ok) {
            refuse_vertex("missing_ps_vs_state: " + vs_reason);
            return;
        }
        if (!worker) {
            CompileV2Module(*vs, Gcn::GetParams(regs.vs_program).code, vs_state_hash, &vs_state,
                            nullptr);
        }
        const u64 vs_key = PipelineStore::ShaderV2ModuleKey(
            ShaderV2::StageHash(vs->pgm_hash, u32(vs->sw_stage), vs_state_hash));
        const auto* vs_module =
            ShaderV2::Allowed(vs->pgm_hash) ? FindV2ModuleByKey(vs_key) : nullptr;
        if (vs_module == nullptr) {
            refuse_vertex("missing_ps_not_generated:vs " + ShaderV2::ModuleRefusal(vs_key));
            return;
        }
        // A draw with no fragment program whose clip distances are emulated gets the old path's
        // generated discard fragment shader; the v2 vertex module alone has no equivalent.
        if (selection.runtime_infos[u32(Shader::SwStage::Fragment)].hw.fs.clip_distance_emulation) {
            refuse_vertex("missing_ps_clip");
            return;
        }
        std::string reason;
        if (!ShaderV2::PairCompatibleVertex(
                *vs, selection.runtime_infos[u32(Shader::SwStage::Vertex)], reason)) {
            refuse_vertex(std::move(reason));
            return;
        }
        selection.modules[u32(Shader::SwStage::Vertex)] = vs_module->module;
        key.stage_hashes[u32(Shader::SwStage::Vertex)] = vs_key;
        selection.v2_backing[u32(Shader::SwStage::Vertex)] =
            old_hashes[u32(Shader::SwStage::Vertex)];
        key.v2_stages = 1u << u32(Shader::SwStage::Vertex);
        selection.v2_descriptors[u32(Shader::SwStage::Vertex)] = &vs_module->descriptors;
        if (worker) {
            return;
        }
        ShaderV2::NotePair(true, {});
        // One line per program: how many depth-only draws now use a v2 vertex module is the
        // change this slice is measured by.
        static std::mutex depth_mutex;
        static std::unordered_set<u64> depth_logged;
        std::scoped_lock depth_lock{depth_mutex};
        if (depth_logged.size() < 32 && depth_logged.insert(vs->pgm_hash).second) {
            std::printf("V2 on: depth-only pair vs %016llx (no ps) bound to the v2 vertex module "
                        "(z %u stencil %u mrt %x samples %u depth %u write %u stencil_test %u)\n",
                        static_cast<unsigned long long>(vs->pgm_hash), u32(key.z_format),
                        u32(key.stencil_format), key.mrt_mask, u32(key.num_samples),
                        u32(regs.depth_control.depth_enable),
                        u32(regs.depth_control.depth_write_enable),
                        u32(regs.depth_control.stencil_enable));
        }
        return;
    }
    // The refused draw is counted per program pair, and the pair summary names the module
    // refusal behind a missing module: which pair carries plan_buffer/plan_table is the unit
    // the next slice is chosen from.
    const auto refuse = [&](std::string reason) {
        if (worker) {
            return;
        }
        ShaderV2::NotePair(false, reason);
        ShaderV2::NotePairDraw(vs->pgm_hash, fs->pgm_hash, std::move(reason));
    };
    if (!worker) {
        CompileV2Module(*vs, Gcn::GetParams(regs.vs_program).code, vs_state_hash,
                        vs_state_ok ? &vs_state : nullptr, nullptr);
    }
    // The fragment module depends on the draw's SPI_PS_INPUT_ADDR/ENA and SPI_PS_INPUT_CNTL
    // state: the old prologue's entry VGPRs and the inputs' locations are module content.
    std::string fs_reason;
    GcnV2::Spirv::FragmentStageInfo fs_state{};
    u64 fs_state_hash = 0;
    const bool fs_state_ok = ShaderV2::BuildFragmentStageInfo(
        *fs, selection.runtime_infos[u32(Shader::SwStage::Fragment)], profile, fs_state,
        fs_reason);
    if (!fs_state_ok) {
        if (!worker) {
            ShaderV2::NoteRefusal(fs_reason);
        }
    } else {
        fs_state_hash = ShaderV2::FragmentStageHash(fs_state) ^
                        (profile.needs_buffer_offsets ? (1ull << 63) : 0);
    }
    if (!worker) {
        CompileV2Module(*fs, Gcn::GetParams(regs.ps_program).code, fs_state_hash, nullptr,
                        fs_state_ok ? &fs_state : nullptr);
    }
    const u64 vs_key = PipelineStore::ShaderV2ModuleKey(
        ShaderV2::StageHash(vs->pgm_hash, u32(vs->sw_stage), vs_state_hash));
    const u64 fs_key = PipelineStore::ShaderV2ModuleKey(
        ShaderV2::StageHash(fs->pgm_hash, u32(fs->sw_stage), fs_state_hash));
    // A cached module does not override the allowlist: a run with a limited list must not bind
    // what an earlier ALLOW=all run left on disk.
    const auto* vs_module = vs_state_ok && ShaderV2::Allowed(vs->pgm_hash)
                                ? FindV2ModuleByKey(vs_key)
                                : nullptr;
    const auto* fs_module = ShaderV2::Allowed(fs->pgm_hash) ? FindV2ModuleByKey(fs_key) : nullptr;
    if (vs_module == nullptr && fs_module == nullptr) {
        if (worker) {
            return;
        }
        ShaderV2::NotePair(false, "not_generated");
        const std::string vs_why = vs_state_ok ? ShaderV2::ModuleRefusal(vs_key) : vs_reason;
        const std::string fs_why = ShaderV2::ModuleRefusal(fs_key);
        std::string detail = "not_generated";
        if (!vs_why.empty()) {
            detail += ":vs " + vs_why;
        }
        if (!fs_why.empty()) {
            detail += ":ps " + fs_why;
        }
        ShaderV2::NotePairDraw(vs->pgm_hash, fs->pgm_hash, std::move(detail));
        return;
    }
    // Mixed pairs: the stage the translator refuses keeps the old module (its vertex fetch,
    // interpolation state and epilogues are exactly what v2 does not emit yet). The other
    // stage's v2 module is bound alone; the interfaces must still agree (PairCompatible).
    if (vs_module == nullptr && selection.modules[u32(Shader::SwStage::Vertex)] == nullptr) {
        refuse("missing_vertex_module");
        return;
    }
    if (fs_module == nullptr && selection.modules[u32(Shader::SwStage::Fragment)] == nullptr) {
        refuse("missing_fragment_module");
        return;
    }
    std::string reason;
    u32 stages = 0;
    if (vs_module != nullptr) {
        stages |= 1u << u32(Shader::SwStage::Vertex);
    }
    if (fs_module != nullptr) {
        stages |= 1u << u32(Shader::SwStage::Fragment);
    }
    if (!ShaderV2::PairCompatible(*vs, selection.runtime_infos[u32(Shader::SwStage::Vertex)], *fs,
                                  selection.runtime_infos[u32(Shader::SwStage::Fragment)],
                                  selection.graphics_key.color_buffers, profile, stages,
                                  fs_module != nullptr ? fs_module->interp
                                                       : ShaderV2::FragmentInterface{},
                                  reason)) {
        refuse(std::move(reason));
        return;
    }
    if (vs_module != nullptr) {
        selection.modules[u32(Shader::SwStage::Vertex)] = vs_module->module;
        key.stage_hashes[u32(Shader::SwStage::Vertex)] = vs_key;
        selection.v2_backing[u32(Shader::SwStage::Vertex)] =
            old_hashes[u32(Shader::SwStage::Vertex)];
        stages |= 1u << u32(Shader::SwStage::Vertex);
    }
    if (fs_module != nullptr) {
        selection.modules[u32(Shader::SwStage::Fragment)] = fs_module->module;
        key.stage_hashes[u32(Shader::SwStage::Fragment)] = fs_key;
        selection.v2_backing[u32(Shader::SwStage::Fragment)] =
            old_hashes[u32(Shader::SwStage::Fragment)];
        stages |= 1u << u32(Shader::SwStage::Fragment);
    }
    key.v2_stages = stages;
    selection.v2_descriptors[u32(Shader::SwStage::Vertex)] = vs_module != nullptr
                                                                 ? &vs_module->descriptors
                                                                 : nullptr;
    selection.v2_descriptors[u32(Shader::SwStage::Fragment)] = fs_module != nullptr
                                                                   ? &fs_module->descriptors
                                                                   : nullptr;
    if (worker) {
        return; // the key is all that is prepared; the GPU thread counts and logs
    }
    ShaderV2::NotePair(true, {});
    // Which pair first drew on v2: the allowlist for a limited run comes from these lines.
    static std::mutex log_mutex;
    static std::unordered_set<u64> logged;
    static std::atomic<u32> log_count{0};
    const u64 pair = HashCombine(vs->pgm_hash, fs->pgm_hash);
    std::scoped_lock lock{log_mutex};
    if (logged.insert(pair).second && log_count.fetch_add(1) < 32) {
        std::printf("V2 on: pair vs %016llx%s ps %016llx%s bound (descriptors vs %zu ps %zu)\n",
                    static_cast<unsigned long long>(vs->pgm_hash),
                    vs_module != nullptr ? " v2" : " old",
                    static_cast<unsigned long long>(fs->pgm_hash),
                    fs_module != nullptr ? " v2" : " old", vs_module != nullptr
                                                               ? vs_module->descriptors.size()
                                                               : 0,
                    fs_module != nullptr ? fs_module->descriptors.size() : 0);
    }
}

vk::ShaderModule PipelineCache::CompileModule(Shader::Info& info, Shader::RuntimeInfo& runtime_info,
                                              std::span<const u32> code, size_t perm_idx,
                                              Shader::Backend::Bindings& binding) {
    LOG_INFO(Render_Vulkan, "Compiling {} shader {:#x} {}", info.hw_stage, info.pgm_hash,
             perm_idx != 0 ? "(permutation)" : "");
    if (CompileTrace()) std::printf("Compile: shader %#llx stage %u permutation %zu%s\n", (unsigned long long)info.pgm_hash, u32(info.hw_stage), perm_idx, runtime_info.hw_stage == Shader::HwStage::Vertex && runtime_info.hw.vs.motion_vectors ? " (motion)" : "");
    DumpShader(code, info.pgm_hash, info.hw_stage, perm_idx, "bin");
    PrioritizeShaderImport(info.pgm_hash);
    CompileTimer timer{BbCompileLog::Kind::Shader, info.pgm_hash, u8(info.hw_stage), u16(perm_idx)};

    // BB_SHADER_CAPTURE: the inputs as they were, for the record.
    const bool capture = BbShaderCapture::Enabled();
    std::optional<Shader::Info> in_info;
    const auto in_runtime_info = runtime_info;
    const auto in_binding = binding;
    // The inputs are kept in the pipeline cache too: a later build translates them again at
    // start instead of compiling while the game runs (shader_rebuild.h).
    const bool keep_input = EmulatorSettings.IsPipelineCacheEnabled();
    if (capture || keep_input) {
        in_info.emplace(info);
        BbShaderCapture::BeginInput();
    }
    const auto ir_program = Shader::TranslateProgram(code, pools, info, runtime_info, profile);
    auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, ir_program, binding);
    if (keep_input) {
        PipelineStore::SaveShaderInput(
            BbShaderCapture::TakeInput(*in_info, in_runtime_info, in_binding, code, perm_idx,
                                       info.flattened_ud_buf),
            info.pgm_hash, perm_idx);
    }
    if (capture) {
        BbShaderCapture::Write(*in_info, in_runtime_info, profile, in_binding, code, perm_idx, spv,
                               info, binding);
    }
    DumpShader(spv, info.pgm_hash, info.hw_stage, perm_idx, "spv");

    const vk::ShaderModule module = CompileSPV(spv, instance.GetDevice());
    PipelineStore::SaveShaderBinary(std::move(spv), info.pgm_hash, perm_idx);
    SetObjectName(instance.GetDevice(), module, GetShaderName(info.hw_stage, info.pgm_hash, perm_idx));
    // BB_SHADER_V2=shadow: translate the same program with v2 and validate the module; the
    // result is never bound. Off by default, so nothing is paid on the normal path.
    ShaderV2Shadow::Try(info, runtime_info, code);
    return module;
}

} // namespace Vulkan
