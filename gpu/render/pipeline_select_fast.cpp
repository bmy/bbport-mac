// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the remembered pipeline selection (pipeline_select_memo.h). Ported from bine
// (pipeline_select_fast.cpp, 2026-10-30). A direct draw whose registers still select what the
// previous one did gets its pipeline without rebuilding the key: each stage's program is checked
// by its hash, its info takes the draw's user data, and its permutation's specialization is
// compared with the draw's resources, as GetProgram does.
#include <algorithm>
#include <cstdio>
#include <cstring>

#include "cp/command_processor.h"
#include "render/pipeline_cache.h"
#ifdef __APPLE__
#include "render/gcn_to_vk.h" // bbport (macOS): the vertex formats
#include "vulkan/instance.h"  // bbport (macOS): IsVertexInputDynamicState
#endif
#include "shader/backend/bindings.h"
#include "shim/bb_env.h"
#include "shader/frontend/fetch_shader.h"
#include "shim/bbport_toggles.h"

namespace Vulkan {

using Shader::HwStage;
using Shader::SwStage;

const GraphicsPipeline* PipelineCache::TryRememberedSelection() {
    // BB_FRAME_STATS: how often the selection was remembered, every 2^18 lookups.
    if (BbStats::enabled && ((remembered_hits + remembered_misses) & 0x3FFFF) == 0x3FFFF) {
        const double all = double(remembered_hits + remembered_misses);
        std::printf("Pipeline selection: %.1f%% remembered, %llu mismatches checked; misses: empty "
                    "%llu, other key %llu, stage %llu, program %llu, fetch %llu, spec %llu, motion "
                    "%llu; not remembered: stages %llu, program %llu, permutation %llu\n",
                    100.0 * double(remembered_hits) / all,
                    (unsigned long long)remembered_mismatches,
                    (unsigned long long)remembered_why[0], (unsigned long long)remembered_why[1],
                    (unsigned long long)remembered_why[2], (unsigned long long)remembered_why[3],
                    (unsigned long long)remembered_why[4], (unsigned long long)remembered_why[5],
                    (unsigned long long)remembered_why[6], (unsigned long long)remembered_why[7],
                    (unsigned long long)remembered_why[8], (unsigned long long)remembered_why[9]);
        std::printf("Pipeline selection: %llu register resets, %.1f blocks a draw looked at, %.1f "
                    "hashed\n", (unsigned long long)select_regs->resets,
                    double(select_regs->blocks_seen) / all,
                    double(select_regs->blocks_hashed) / all);
        select_regs->resets = select_regs->blocks_seen = select_regs->blocks_hashed = 0;
        remembered_why = {};
        remembered_hits = remembered_misses = 0;
    }
    const auto& regs = liverpool->regs;
    select_key = select_regs->Update(regs, liverpool->pipe_dirty);
    auto& r = remembered[select_key.low % RememberedSlots];
    if (!r.pipeline || !(r.key == select_key)) {
        ++remembered_misses;
        ++remembered_why[r.pipeline ? 1 : 0];
        return nullptr;
    }
    u32 reason = 2;
    const auto forget = [&]() -> const GraphicsPipeline* {
        r.pipeline = nullptr;
        ++remembered_misses;
        ++remembered_why[reason];
        return nullptr;
    };
    sel.motion = r.motion;
    // As RefreshGraphicsKey has it when the stages are looked up: the targets' formats.
    std::memset(&sel.graphics_key, 0, sizeof(GraphicsPipelineKey));
    FillColorTargets(regs, sel.graphics_key);
    Shader::Backend::Bindings binding{};
    for (auto& s : r.stages) {
        const auto* pgm = regs.ProgramForStage(u32(s.hw));
        if (!pgm || !pgm->Address<u32*>() || !LooksLikeProgram(pgm->Address<u32*>(), s.hw, true)) {
            return forget();
        }
        const auto params = Gcn::GetParams(*pgm);
        reason = 3;
        if (params.hash != s.hash) {
            return forget(); // another program at that address
        }
        reason = 4;
        const bool vertex = s.sw == SwStage::Vertex;
        const auto before = binding;
        binding = Shader::Backend::StageStart(vertex, binding);
        const auto& runtime_info = BuildRuntimeInfo(sel, s.hw, s.sw);
        Program& program = *s.program;
        if (!RefreshProgramInfo(program, params, false)) {
            return forget();
        }
        auto& info = program.info;
        const auto* fetch_data = Shader::Gcn::ParseFetchShaderRef(info);
        reason = 5;
        if (!program.modules[s.perm].spec.Matches(info, runtime_info, profile, binding,
                                                  fetch_data)) {
            return forget();
        }
#ifdef __APPLE__
        // bbport (macOS): without dynamic vertex input (KosmicKrisp) the pipeline is specialized
        // on the attribute formats (RefreshGraphicsKey), which the register hash and Matches()
        // do not see: a V# switching between two formats of one class would keep the old static
        // vertex input. The formats are compared as the key makes them.
        reason = 5;
        if (vertex && fetch_data && !instance.IsVertexInputDynamicState()) {
            const auto& formats = r.pipeline->GetGraphicsKey().vertex_buffer_formats;
            u32 vertex_binding = 0;
            for (const auto& attrib : fetch_data->attributes) {
                if (vertex_binding >= MaxVertexBufferCount) {
                    return forget();
                }
                const auto& buffer = attrib.GetSharp(info);
                vk::Format format =
                    GcnToVk::TrySurfaceFormat(buffer.GetDataFmt(), buffer.GetNumberFmt());
                if (format == vk::Format::eUndefined &&
                    buffer.GetDataFmt() != Gcn::DataFormat::FormatInvalid) {
                    format = vk::Format::eR32G32B32A32Sfloat; // as RefreshGraphicsKey
                }
                if (formats[vertex_binding++] != format) {
                    return forget();
                }
            }
        }
#endif
        info.AddBindings(binding);
        program.last_used = s.perm;
        if (vertex) {
            binding = before;
        }
    }
    const auto vs = std::ranges::find(r.stages, SwStage::Vertex, &RememberedSelection::Stage::sw);
    const bool motion = MotionPossible(regs) &&
                        MotionWanted(vs != r.stages.end() ? &vs->program->info : nullptr);
    reason = 6;
    if (motion != r.motion) {
        return forget();
    }
    ++remembered_hits;
    return r.pipeline;
}

void PipelineCache::ForgetRemembered() {
    if (remembered) {
        for (size_t i = 0; i < RememberedSlots; ++i) {
            remembered[i] = {};
        }
    }
}

void PipelineCache::RememberSelection(const GraphicsPipeline* pipeline) {
    auto& slot = remembered[select_key.low % RememberedSlots];
    slot.pipeline = nullptr;
    const auto& regs = liverpool->regs;
    // The plain vertex-fragment configuration (the hardware stages of most draws); geometry and
    // tessellation stages take the full selection.
    if (regs.stage_enable.raw != Gcn::ShaderStageEnable::VgtStages::Vs) {
        ++remembered_why[7];
        return;
    }
    RememberedSelection r{.key = select_key, .pipeline = pipeline, .motion = sel.motion};
    for (const auto [hw, sw] : {std::pair{HwStage::Fragment, SwStage::Fragment},
                                std::pair{HwStage::Vertex, SwStage::Vertex}}) {
        const auto* info = sel.infos[u32(sw)];
        if (!info) {
            continue;
        }
        const auto* pgm = regs.ProgramForStage(u32(hw));
        if (!pgm || !pgm->Address<u32*>() || !Gcn::DirectBinaryInfo(pgm->Address<u32*>())) {
            ++remembered_why[8];
            return;
        }
        const u64 hash = Gcn::GetParams(*pgm).hash;
        const auto found = program_cache.find(hash);
        if (found == program_cache.end()) {
            ++remembered_why[8];
            return;
        }
        Program* program = found.value().get();
        // The permutation GetProgram took is the one it noted last.
        if (&program->info != info || program->last_used >= program->modules.size() ||
            program->modules[program->last_used].module != sel.modules[u32(sw)]) {
            ++remembered_why[9];
            return;
        }
        r.stages.push_back({program, program->last_used, hash, hw, sw});
    }
    slot = r;
}

} // namespace Vulkan
