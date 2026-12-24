// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the game's shader programs and the pipelines built from them. A program is a
// guest shader (by the hash of its code) with its translated permutations; a pipeline is keyed by
// the permutations of its stages and the fixed-function state. The GPU thread selects (and, when
// missing, creates) them per draw; draw-preparation workers select ahead of it, read-only. New
// graphics pipelines of passes drawn every frame are compiled on worker threads
// (BB_ASYNC_PIPELINES). Everything created is written to the pipeline cache on disk and preloaded
// at the next start (pipeline_store.cpp).
#pragma once

#include <chrono>

#include <functional>

#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <tsl/robin_map.h>

#include "render/pipeline.h"
#include "render/pipeline_select_memo.h"
#include "render/shader_v2.h"
#include "shader/profile.h"
#include "shader/recompiler.h"
#include "shader/specialization.h"
#include "vulkan/descriptor_heap.h"

namespace BbCp {
class CommandProcessor;
}

namespace Gcn {
union Regs;
}

namespace Serialization {
struct Archive;
}

namespace GcnV2::Spirv {
struct VertexStageInfo;
}

namespace Vulkan {

class Instance;
class Scheduler;
namespace DriverPcache {
class Saver;
}

/// A guest shader program and its translated permutations (one per specialization).
struct Program {
    struct Module {
        vk::ShaderModule module;
        Shader::StageSpecialization spec;
    };
    static constexpr size_t MaxPermutations = 8;
    using ModuleList = boost::container::small_vector<Module, MaxPermutations>;

    Shader::Info info;
    ModuleList modules{};
    size_t last_used = 0; ///< permutation of the previous lookup, compared first
    /// `info` as translated, for draw-preparation workers (they must not read `info`, whose user
    /// data the GPU thread rewrites every draw). Guarded by PipelineCache::programs_mutex.
    std::unique_ptr<Shader::Info> info_template;

    Program() = default;
    Program(Shader::HwStage stage, Shader::SwStage l_stage, Shader::ShaderParams params)
        : info{stage, l_stage, params} {}

    void AddPermut(vk::ShaderModule module, Shader::StageSpecialization&& spec) {
        modules.emplace_back(module, std::move(spec));
    }

    /// At its index as cached: permutation hashes include the index.
    void InsertPermut(vk::ShaderModule module, Shader::StageSpecialization&& spec,
                      size_t perm_idx) {
        modules.resize(std::max(modules.size(), perm_idx + 1));
        modules[perm_idx] = {module, std::move(spec)};
    }
};

/// Indirect draws: the user data registers the vertex and instance offsets go to.
struct DrawIndirectParams {
    u16 vertex_sgpr_offset;
    u32 instance_sgpr_offset;
};

/// BB_SHADER_V2=on: one program's module from the v2 translator, kept in memory only, with the
/// descriptor layout the module was generated for (bindings are Plan slots; the runtime binder
/// rebuilds each sharp from the stage's flattened user data).
struct V2ProgramModule {
    vk::ShaderModule module;
    std::vector<ShaderV2::DescriptorBinding> descriptors;
    ShaderV2::FragmentInterface interp; ///< Generated::interp (fragment stage's VINTRP slots)
};

/// BB_SHADER_V2=on: one program's module from the v2 translator, kept in memory only, with the
/// descriptor layout the module was generated for (bindings are Plan slots above

/// The state of one pipeline selection. The GPU thread owns one (PipelineCache::sel);
/// draw-preparation workers use their own with their register copies.
struct PipelineSelection {
    const Gcn::Regs* regs{};
    std::array<Shader::RuntimeInfo, MaxShaderStages> runtime_infos{};
    std::array<const Shader::Info*, MaxShaderStages> infos{};
    std::array<vk::ShaderModule, MaxShaderStages> modules{};
    /// The v2 stages' draw-time descriptor sources (PipelineCache::v2_modules entries).
    std::array<const std::vector<ShaderV2::DescriptorBinding>*, MaxShaderStages> v2_descriptors{};
    /// The old permutation hash (ShaderMeta) each v2 stage's selection came from: saved with
    /// the pipeline so a preload restores the Program::info and draw state (v2_backing).
    std::array<u64, MaxShaderStages> v2_backing{};
    std::optional<Shader::Gcn::FetchShaderData> fetch_shader{};
    GraphicsPipelineKey graphics_key{};
    bool motion = false;
    DrawIndirectParams draw_indirect_params{};
    struct PrepWorker* worker{}; ///< set: read-only selection for a draw-preparation worker
};

/// A draw-preparation worker's own program state (see vk_draw_prep.h).
struct PrepWorker {
    struct Stage {
        const Program* program;
        u64 hash;
        Shader::HwStage hw_stage;
        VAddr pgm_base;
        const std::vector<u32>* flat;
    };
    // Node-based: stages keep pointers to these Infos while later stages are inserted.
    std::unordered_map<const Program*, Shader::Info> infos;
    boost::container::static_vector<Stage, MaxShaderStages> stages;
    bool failed = false;
};

struct PreparedDraw;
class PipelineCompiler;

class PipelineCache {
public:
    [[nodiscard]] const Instance& GetInstance() const noexcept {
        return instance;
    }
    explicit PipelineCache(const Instance& instance, Scheduler& scheduler,
                           BbCp::CommandProcessor* liverpool, u32 sparse_page_shift);
    ~PipelineCache();

    /// Preloads the pipeline cache on disk: after the object motion buffers exist (their
    /// addresses decide whether cached motion shaders are valid).
    void Preload() {
        WarmUp();
        StartShaderImport();
    }

    /// Closes the pipeline cache on disk (writes what is pending).
    void Sync();

    /// Makes what the GPU wrote over a range readable by the CPU (the rasterizer's ReadMemory):
    /// for programs the game copies into place with the GPU.
    void SetProgramMemorySync(std::function<void(VAddr, u64)> sync) {
        program_memory_sync = std::move(sync);
    }
    /// GPU command thread: before reading program code, the GPU's writes there (a copy into place
    /// queued before the draw) are waited for.
    void SetProgramWriteSync(std::function<void(VAddr, u64)> sync) {
        program_write_sync = std::move(sync);
    }

    /// `indirect`: the draw's arguments are in memory (never skipped while compiling).
    const GraphicsPipeline* GetGraphicsPipeline(const DrawIndirectParams params = {},
                                                const PreparedDraw* prepared = nullptr,
                                                bool indirect = false);

    /// Worker side of draw preparation: selects the pipeline key for `sel.regs` without
    /// creating anything. False when a program or permutation does not exist yet.
    bool PrepareGraphicsPipeline(PipelineSelection& sel);

    /// GPU-thread side: the pipeline for a prepared draw after checking that registers and
    /// flattened user data match; null to take the regular path.
    const GraphicsPipeline* TryPreparedPipeline(const PreparedDraw& prepared);

    /// The prepared draw the last GetGraphicsPipeline used, or null (regular path).
    [[nodiscard]] const PreparedDraw* UsedPrepared() const noexcept {
        return used_prepared;
    }

    const ComputePipeline* GetComputePipeline();

    /// Registers a packet carried to the recording thread (before it clears them): what the
    /// remembered selection compares (pipeline_select_memo.h).
    void NoteRegsSent(const Gcn::RegDirty& dirty) {
        if (select_regs) {
            select_regs->Accumulate(dirty);
        }
    }
    /// The recording thread's registers were resynchronized: every register counts as changed.
    void ForgetSelection() {
        if (select_regs) {
            select_regs->Invalidate();
        }
    }

    /// A stage's translation: its Info, module, fetch shader and permutation hash.
    using Result = std::tuple<const Shader::Info*, vk::ShaderModule,
                              std::optional<Shader::Gcn::FetchShaderData>, u64>;
    Result GetProgram(PipelineSelection& sel, Shader::HwStage stage, Shader::SwStage l_stage,
                      const Shader::ShaderParams& params, Shader::Backend::Bindings& binding);

    static std::string GetShaderName(Shader::HwStage stage, u64 hash,
                                     std::optional<size_t> perm = {});

    auto& GetProfile() const {
        return profile;
    }

private:
    bool RefreshGraphicsKey(PipelineSelection& sel);
    bool RefreshGraphicsStages(PipelineSelection& sel);
    /// A stage's program info for this draw (its base, user data, flattened user data); false
    /// when its fetch shader does not decode (the draw is skipped).
    bool RefreshProgramInfo(Program& program, const Shader::ShaderParams& params, bool worker);
    /// Whether a G-buffer draw with these registers may write motion vectors, and whether its
    /// vertex stage `vs` (user data current) has a bone palette (RefreshGraphicsKey).
    bool MotionPossible(const Gcn::Regs& regs) const;
    /// The key's color targets from the registers (what the fragment stage's runtime info takes);
    /// returns how many are bound.
    static u32 FillColorTargets(const Gcn::Regs& regs, GraphicsPipelineKey& key);
    bool MotionWanted(const Shader::Info* vs) const;

    // Direct draws' selections by the key of their registers, reused while their programs and
    // specializations still hold (pipeline_select_fast.cpp).
    struct RememberedSelection {
        struct Stage {
            Program* program;
            size_t perm;
            u64 hash;
            Shader::HwStage hw;
            Shader::SwStage sw;
        };
        RegsState::Key key{};
        const GraphicsPipeline* pipeline = nullptr; ///< null: an empty slot
        boost::container::static_vector<Stage, 2> stages;
        bool motion = false;
    };
    static constexpr size_t RememberedSlots = 4096;
    const GraphicsPipeline* TryRememberedSelection();
    void RememberSelection(const GraphicsPipeline* pipeline);
    void ForgetRemembered();
    std::unique_ptr<RememberedSelection[]> remembered;
    std::unique_ptr<RegsState> select_regs;
    RegsState::Key select_key{}; ///< the key of the draw being selected
    u64 remembered_hits = 0, remembered_misses = 0, remembered_mismatches = 0;
    std::array<u64, 10> remembered_why{}; ///< statistics: misses and refusals by reason
    bool RefreshComputeKey();
    Result LookUpProgram(PipelineSelection& sel, const Shader::RuntimeInfo& runtime_info,
                         const Shader::ShaderParams& params, Shader::Backend::Bindings& binding,
                         Shader::HwStage hw_stage);

    void DumpShader(std::span<const u32> code, u64 hash, Shader::HwStage stage, size_t perm_idx,
                    std::string_view ext);
    vk::ShaderModule CompileModule(Shader::Info& info, Shader::RuntimeInfo& runtime_info,
                                   std::span<const u32> code, size_t perm_idx,
                                   Shader::Backend::Bindings& binding);
    const Shader::RuntimeInfo& BuildRuntimeInfo(PipelineSelection& sel, Shader::HwStage stage,
                                                Shader::SwStage l_stage);
    /// BB_SHADER_V2=on: translates a program for the v2 runtime adapter once and keeps the
    /// module (keyed by program, stage and the stage's draw state). Refusals are counted by
    /// ShaderV2. A vertex module needs the fetch shader state; without it the module cannot be
    /// equivalent and is not built.
    void CompileV2Module(const Shader::Info& info, std::span<const u32> code, u64 stage_state,
                         const GcnV2::Spirv::VertexStageInfo* vertex,
                         const GcnV2::Spirv::FragmentStageInfo* fragment);
    /// The v2 module by PipelineStore::ShaderV2ModuleKey (a pipeline key's stage hash); null
    /// when the translator refused it.
    [[nodiscard]] const V2ProgramModule* FindV2ModuleByKey(u64 key) const;
    /// The pair half of the v2 gate: both stages' modules exist and fit this draw's state, so the
    /// selection swaps them in and marks the pipeline key. Counts refusals by reason.
    void TryV2Stages(PipelineSelection& sel);

    // The pipeline cache on disk (pipeline_store.cpp).
    void WarmUp();
    void SaveProfile();
    void DropPreloaded();
    bool LoadComputePipeline(Serialization::Archive& ar);
    /// A preloaded graphics pipeline still to create (WarmUp creates them on several threads).
    using PreloadJob = std::pair<GraphicsPipelineKey, std::function<std::unique_ptr<GraphicsPipeline>()>>;
    bool LoadGraphicsPipeline(Serialization::Archive& ar, std::vector<PreloadJob>& jobs);
    bool LoadPipelineStage(Serialization::Archive& ar, size_t stage,
                           const Shader::StageSpecialization** spec = nullptr);

    const Instance& instance;
    Scheduler& scheduler;
    BbCp::CommandProcessor* liverpool;
    DescriptorHeap desc_heap;
    vk::UniquePipelineCache pipeline_cache;
    /// The driver cache's file (driver_pcache.h): destroyed before the cache it snapshots.
    std::unique_ptr<DriverPcache::Saver> driver_pcache;
    Shader::Profile profile{};
    Shader::Pools pools;
    tsl::robin_map<size_t, std::unique_ptr<Program>> program_cache;
    std::function<void(VAddr, u64)> program_memory_sync;
    std::function<void(VAddr, u64)> program_write_sync;
    /// Program addresses synchronized without making them whole, and when (GPU command thread).
    std::unordered_map<VAddr, std::chrono::steady_clock::time_point> program_sync_tried;
    bool ProgramDecodes(const Shader::ShaderParams& params, Shader::HwStage stage);
    bool LooksLikeProgram(const u32* code, Shader::HwStage stage, bool may_sync);
    bool SyncProgramMemory(VAddr address, u64 size);
    /// Exclusive for program/permutation insertions, shared for worker lookups.
    std::shared_mutex programs_mutex;
    const PreparedDraw* used_prepared = nullptr;
    tsl::robin_map<ComputePipelineKey, std::unique_ptr<ComputePipeline>> compute_pipelines;
    tsl::robin_map<GraphicsPipelineKey, std::unique_ptr<GraphicsPipeline>> graphics_pipelines;
    /// BB_SHADER_V2=on: modules of programs that fit the slice, by ShaderV2ModuleKey(stage
    /// hash). The GPU thread inserts; draw-preparation workers read (the entries never move and
    /// are never erased, so a returned pointer stays valid).
    std::unordered_map<u64, V2ProgramModule> v2_modules;
    mutable std::shared_mutex v2_mutex;
    std::unordered_set<u64> v2_checked;
    PipelineSelection sel{}; ///< GPU thread selection state
    ComputePipelineKey compute_key{};

    /// BB_ASYNC_PIPELINES: a new graphics pipeline of a pass drawn every frame is compiled on
    /// worker threads (PipelineCompiler) while its draws go without it for a frame or two,
    /// instead of the game standing still for the driver (18 ms a pipeline on a GTX 1060, 1-4 s
    /// hitches on a first session). Other passes (one-time renders) compile at once.
    struct PendingPipeline;
    /// Per render target (its address): the frames in a row draws went to it.
    struct TargetStreak {
        u32 last_frame = ~0u;
        u32 frames = 0;
    };
    void NoteDrawTarget(const Gcn::Regs& regs);
    bool AsyncSkippable(const PipelineSelection& sel, bool indirect);
    const GraphicsPipeline* CompileInBackground(const PipelineSelection& sel, bool urgent = false);
    const GraphicsPipeline* FinishPipeline(const GraphicsPipelineKey& key, PendingPipeline& job);
    tsl::robin_map<GraphicsPipelineKey, std::shared_ptr<PendingPipeline>> pending_graphics;
    std::unordered_map<u64, TargetStreak> target_streaks;
    u64 last_target = 0;
    u32 last_target_frame = ~0u;
    u32 stats_frame = ~0u;
    u64 frame_start_draws = 0, last_frame_draws = 0;
    u32 stats_printed = 0;
    u64 async_started = 0, async_skipped = 0, async_waited = 0; ///< statistics
    u64 async_gave_up = 0; ///< bbport (macOS): draws that stopped waiting (SyncWaitMs)
    /// bbport (macOS): AsyncSkippable's draw goes to a target drawn every frame (so a frame
    /// without it is redrawn next frame): only those stop waiting for a slow pipeline.
    bool redrawn_every_frame = false;
    PipelineCompiler& Compiler();
    /// The preloaded graphics pipelines, created in the background while the game starts (a cold
    /// driver cache: about a minute on a 4-thread laptop with NVIDIA); a draw that needs one first
    /// creates it itself (pending_graphics). BB_PRELOAD_BACKGROUND=0: before the game starts.
    void QueuePreloaded(std::vector<PreloadJob>& jobs);
    std::atomic<u32> preload_done{0};
    u32 preload_total = 0;
    std::chrono::steady_clock::time_point preload_start{};

    /// Shader recipes (shader_rebuild.h, pipeline_store.cpp): the programs of the recorded game
    /// translated for this GPU by a background process (bb-probe --import-shaders) at start,
    /// then merged into this cache a few programs a frame, their pipelines created on the
    /// compiler's threads.
    struct ShaderImport;
    void StartShaderImport();
    /// The game needs this program now (pipeline_compile.cpp): an import still translating puts
    /// it ahead of its queue.
    void PrioritizeShaderImport(u64 hash);
#ifdef _WIN32
    static bool LaunchShaderImport(ShaderImport& state);
#endif
    /// GPU thread: merges what the import process wrote once it has finished.
    void PollShaderImport() {
        if (import_ready.load(std::memory_order_relaxed)) [[unlikely]] {
            MergeShaderImport(false);
        }
    }
    void MergeShaderImport(bool at_start);
    // Its steps (pipeline_import.cpp): one program's files, the permutations of one the game
    // translated meanwhile, one pipeline key and the pipeline it names.
    void MergeImportedProgram(ShaderImport& state, size_t index);
    void AdoptImportedProgram(ShaderImport& state, u64 hash, std::span<const size_t> perms);
    void MergeImportedKey(ShaderImport& state, std::vector<u8>&& bytes);
    void QueueImportedCompute(ShaderImport& state, Serialization::Archive& ar);
    void QueueImportedGraphics(ShaderImport& state, Serialization::Archive& ar);
    /// An imported permutation of a program the game translated meanwhile (programs_mutex held):
    /// its index there, the one with its specialization or a new one appended (saved under it).
    std::optional<size_t> AdoptImportedPermutation(std::vector<u8>&& meta, std::vector<u32>&& spv,
                                                   std::vector<u8>&& input);
    std::atomic<bool> import_ready{false};
    std::unique_ptr<ShaderImport> import; ///< destroyed after the compiler (its jobs done)

    std::unique_ptr<PipelineCompiler> preload_compiler; ///< QueuePreloaded's threads
    std::unique_ptr<PipelineCompiler> compiler; ///< last: its threads are joined first
};

} // namespace Vulkan
