// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Based on godlyfast/bloodborne_pc@006fa719 by Tim: whether a clear shader (cs 8b355b5a) may be
// replaced by a Vulkan clear of the image the texture cache holds at its target
// (Rasterizer::IsComputeImageClear). vkCmdClearColorImage writes the color in the image's create
// format, and the cache can hold an image created in another format of the same size there:
// FindImage reuses one of any format of the same class through a view. R32Sfloat where the game
// now draws R8G8B8A8Unorm got the color as float bits; the SSR mask (ps 749e4f9e, 428x240) was
// garbage and the blur chain smeared the world for as long as the game kept those addresses.
#pragma once

#include <cstdint>

namespace BbClearFormat {

/// Experiment bit (the second number of BB_TOGGLE_FILE): the clear is replaced on an image of any
/// format again, as before, for a live A/B of the smear in one load. 512 is ShadowGpuWrites in
/// the same number (bbport_toggles); 262144 is free there.
inline constexpr std::uint64_t AllowMismatch = 262144;

enum class Verdict {
    Replace,         ///< the image's create format is the one the shader writes
    Unmapped,        ///< the shader's data and number format have no Vulkan format: the shader runs
    Mismatch,        ///< the image was created in another format: the shader runs
    ReplaceMismatch, ///< either of the two, replaced anyway (experiment AllowMismatch)
};

/// `requested`: the Vulkan format of the shader's target buffer (GcnToVk::TrySurfaceFormat of its
/// data and number format; the zero value, eUndefined, when the pair has none), `created`: the
/// image's create format. Not replaced, the shader runs and writes the game's memory, from which
/// the texture cache refreshes the image.
template <typename Format>
constexpr Verdict Decide(Format requested, Format created, bool allow_mismatch) {
    if (requested != Format{} && requested == created) {
        return Verdict::Replace;
    }
    if (allow_mismatch) {
        return Verdict::ReplaceMismatch;
    }
    return requested == Format{} ? Verdict::Unmapped : Verdict::Mismatch;
}

} // namespace BbClearFormat
