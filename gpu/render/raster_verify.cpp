// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_SHADER_V2=verify, the per-draw comparison of the v2 module pair with
// the old pipeline (render/shader_v2_verify.h holds the scratch targets and the comparison).
//
// Not ported from bine yet: its version binds both module pairs into DrawBindingContext objects,
// while this renderer keeps the collected bindings in Rasterizer members (set_writes, push_data,
// vertex_binds) that the real draw records right after the pass begins. A second BindResources
// here would overwrite them, so the comparison needs the bindings saved and re-recorded around
// the two scratch passes. Until then verify mode still gates the draws and counts them
// (BbStats::v2_draws), but compares nothing: say so once instead of reporting a clean result.

#include <cstdio>

#include "render/rasterizer.h"
#include "render/shader_v2.h"

namespace Vulkan {

void Rasterizer::VerifyV2Draw(const GraphicsPipeline* pipeline, const RenderState& state,
                              bool is_indexed, const VerifyDraw& draw) {
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::printf("V2 verify: the old/v2 scratch comparison is not ported; draws are only "
                    "gated and counted\n");
    }
    (void)pipeline;
    (void)state;
    (void)is_indexed;
    (void)draw;
}

} // namespace Vulkan
