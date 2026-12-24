// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, runtime binder: the image and sampler variants of one plan slot. The
// old path's BindTextures reads the T#/S# from the flattened user data, applies the rewrites
// the frontend recognized (sampler edits, cube), builds the view with ImageViewInfo and binds
// the sampler with the draw's bias. The v2 ABI binds the same objects, so the variant rules
// live here instead of inside the descriptor loop.
#pragma once

#include "common/types.h"
#include "gcn/sharps.h"

namespace Vulkan::V2BindImage {

/// An S# and the LOD bias to bind it with.
struct SamplerChoice {
    Gcn::Sampler sharp{};
    float extra_lod_bias = 0.0f;
};

/// The S# a v2 plan slot is bound with. `usage` and `sampler_edits` are the plan slot's
/// (GcnV2::Plan::Usage bits and SamplerEdit bits the shader made). A gather level zero slot
/// gets the point-filtered clone the four-sample lowering needs
/// (Plan::GatherLevelZeroSampler). The extra LOD bias the upscaler adds to scene textures is
/// kept off depth-compare samplers (the old path's BindSamplers does the same) and off the
/// gather clone, whose explicit LOD 0 must stay exact.
[[nodiscard]] SamplerChoice PrepareSampler(u32 usage, u32 sampler_edits, Gcn::Sampler sharp,
                                           bool depth, float extra_lod_bias);

} // namespace Vulkan::V2BindImage
