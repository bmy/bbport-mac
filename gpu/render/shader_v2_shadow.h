// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 8: the shadow hook. With BB_SHADER_V2=shadow every program the
// game actually compiles is also run through the v2 translator and SPIR-V generator with the
// draw's real POS1..3 map; the module is validated and discarded. The old path stays in charge:
// no descriptor, key or cache depends on the shadow result. Off by default; the cost is paid
// only when the switch is set.
#pragma once

#include <span>

#include "common/types.h"
#include "shader/v2/spirv/spirv.h"

namespace Shader {
struct Info;
struct RuntimeInfo;
} // namespace Shader

namespace Vulkan::ShaderV2Shadow {

/// BB_SHADER_V2=shadow (any other value, or unset: off).
[[nodiscard]] bool Enabled();

/// The POS1..POS3 map as BuildRuntimeInfo filled it from PA_CL_VS_OUT_CNTL. GCN-only flags
/// (edge, kill, cut) have no Vulkan output and become None.
[[nodiscard]] GcnV2::Spirv::VertexExportMap
ExportMapFromRuntimeInfo(const Shader::RuntimeInfo& runtime_info);

/// Runs the v2 pipeline for `code` and counts the result. The export map comes from
/// `runtime_info` (the draw being compiled); the module is never used. Called once per
/// compiled program (info.pgm_hash) under BB_SHADER_V2=shadow.
///
/// `subgroup_size` is the wave the runtime would create the pipeline with: 64 when
/// VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{64} applies (render/pipeline.cpp's
/// Wave64), otherwise the device's default. GCN lane masks are 64-bit, so v2 refuses anything
/// else (NVIDIA wave32) and the refusal is counted instead of translating a module that could
/// not be bound.
void Try(const Shader::Info& info, const Shader::RuntimeInfo& runtime_info,
         std::span<const u32> code, u32 subgroup_size);

} // namespace Vulkan::ShaderV2Shadow
