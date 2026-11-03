// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/abi_v2/spec_constants.h"

#include <algorithm>

namespace Shader::AbiV2 {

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

} // namespace Shader::AbiV2
