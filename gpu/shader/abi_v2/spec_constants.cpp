// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/abi_v2/spec_constants.h"

#include <algorithm>

#include "shim/bb_env.h"

namespace Shader::AbiV2 {

bool Enabled() {
    static const bool enabled = [] { return bb_env_on("BB_SPEC_CONST") != 0; }();
    return enabled;
}

void FillColorConstants(std::span<u32> values,
                        const std::array<PsColorBuffer, MaxColorBuffers>& color_buffers) {
    std::ranges::fill(values, 0u);
    for (u32 cb = 0; cb < MaxColorBuffers; ++cb) {
        const auto& color = color_buffers[cb];
        for (u32 component = 0; component < 4; ++component) {
            values[ColorSwizzleSpecId(cb, component)] = u32(color.swizzle.array[component]);
        }
        values[ColorExportFormatSpecId(cb)] = u32(color.export_format);
        values[ColorConversionSpecId(cb)] = u32(color.num_conversion);
        values[ColorSelfScaleSpecId(cb)] = color.blend_self_scale ? 1u : 0u;
    }
}

void NormalizeRuntimeInfo(RuntimeInfo& runtime_info) {
    if (!Enabled() || runtime_info.hw_stage != HwStage::Fragment) {
        return;
    }
    for (auto& color : runtime_info.hw.fs.color_buffers) {
        color.num_conversion = {};
        // Zero is a different module (an export that writes nothing); every non-zero format is
        // one module, with the actual format a specialization constant.
        if (color.export_format != ::Gcn::ShaderExportFormat::Zero) {
            color.export_format = ::Gcn::ShaderExportFormat::ABGR_32;
        }
        color.blend_self_scale = 0;
        color.swizzle = {};
    }
}

bool RuntimeInfoEquals(const RuntimeInfo& a, const RuntimeInfo& b) {
    if (&a == &b) {
        return true;
    }
    if (!Enabled()) {
        return a == b;
    }
    if (a.hw_stage != b.hw_stage || a.sw_stage != b.sw_stage || !(a.props == b.props) ||
        !a.HasSameSwInfo(b.sw)) {
        return false;
    }
    if (a.hw_stage != HwStage::Fragment) {
        return a.HasSameHwInfo(b.hw);
    }
    const auto& x = a.hw.fs;
    const auto& y = b.hw.fs;
    if (x.en_flags != y.en_flags || x.addr_flags != y.addr_flags ||
        x.num_inputs != y.num_inputs || x.z_export_format != y.z_export_format ||
        x.num_samples != y.num_samples || x.mrtz_mask != y.mrtz_mask ||
        x.front_face_all_bits != y.front_face_all_bits ||
        x.dual_source_blending != y.dual_source_blending ||
        x.clip_distance_emulation != y.clip_distance_emulation ||
        x.motion_vectors != y.motion_vectors) {
        return false;
    }
    if (!std::ranges::equal(x.inputs.begin(), x.inputs.begin() + x.num_inputs, y.inputs.begin(),
                            y.inputs.begin() + y.num_inputs)) {
        return false;
    }
    for (size_t i = 0; i < x.color_buffers.size(); ++i) {
        const auto& p = x.color_buffers[i];
        const auto& q = y.color_buffers[i];
        // num_conversion, the exact non-zero export format, blend_self_scale and swizzle are
        // specialization constants now; data_format/num_format decide the SPIR-V type and stay
        // in the key. Zero is not the same code as "some format": it writes nothing.
        const bool p_writes = p.export_format != ::Gcn::ShaderExportFormat::Zero;
        const bool q_writes = q.export_format != ::Gcn::ShaderExportFormat::Zero;
        if (p_writes != q_writes || p.data_format != q.data_format ||
            p.num_format != q.num_format) {
            return false;
        }
    }
    return true;
}

} // namespace Shader::AbiV2
