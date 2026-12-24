// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, compute slice: BB_SHADER_V2=on (and BB_SHADER_V2_COMPUTE not =0) routes
// a dispatch through a v2 compute module. The module is translated with the dispatch's
// COMPUTE_* state (LocalSize, the TGID SGPRs, the user-data count and the LDS window), and the
// gate accepts only the plan resources the compute binder can rebuild from the user data the way
// the old compute path binds them: V# buffers (also table descriptors), store-only storage
// images, the GDS window, sampled images/samplers, LDS (Workgroup storage, no descriptor) and
// constant tables. Everything else keeps the old pipeline, counted by reason.
#pragma once

#include <span>

#include "common/types.h"

namespace Gcn {
struct ComputeProgram;
}

namespace Vulkan {

class Instance;
struct PipelineSelection;

namespace ShaderV2Compute {

/// BB_SHADER_V2=on plus BB_SHADER_V2_COMPUTE=1: translate the dispatch's program with v2 and,
/// when the plan is bindable, replace the selection's module and descriptor list and give
/// `compute_key` a value distinct from the old pipeline's (so both pipelines live in the cache
/// side by side).
/// A refusal leaves the selection alone; refusals are counted once per program and state.
void TryStage(PipelineSelection& selection, const Gcn::ComputeProgram& cs,
              std::span<const u32> code, const Instance& instance, u64& compute_key);

/// The dispatch counters and the per-program refusal reasons (the exit summary).
void PrintSummary();

} // namespace ShaderV2Compute
} // namespace Vulkan
