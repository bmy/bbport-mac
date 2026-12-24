// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_SHADER_V2=verify, the per-draw proof that a v2 draw renders what the
// old pipeline renders. For every draw the v2 pair is bound to, the same draw is recorded twice
// into two scratch colour targets of the target's format: once with the old pipeline (both old
// modules) and once with the v2 pair. Both are copied to host memory and compared (differing
// pixels, the largest code/float delta), keyed by the pixel shader's program hash. Debug only:
// the GPU is finished per verified draw, so the draw cannot run ahead of the comparison.
#pragma once

#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

#include "common/types.h"
#include "textures/image.h"
#include "vulkan/vk_common.h"

namespace VideoCore {
class Buffer;
}

namespace Vulkan {
class Instance;
class Scheduler;
} // namespace Vulkan

namespace Vulkan::ShaderV2 {

/// One scratch colour target and the host copy of it.
struct ScratchTarget {
    VideoCore::HostImage image;
    vk::UniqueImageView view;
    vk::ImageLayout layout = vk::ImageLayout::eUndefined;
    std::unique_ptr<VideoCore::Buffer> host;
};

/// The two scratch targets of a colour target shape (format and extent).
struct ScratchPair {
    vk::Format format = vk::Format::eUndefined;
    u32 width = 0;
    u32 height = 0;
    std::array<ScratchTarget, 2> targets;
};

class Verifier {
public:
    Verifier(const Instance& instance, Scheduler& scheduler);
    ~Verifier();

    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;

    /// The scratch pair for this shape (made once); null when the format is compressed.
    ScratchPair* Targets(vk::Format format, u32 width, u32 height);

    /// Records the transitions to and the copies into the pair's host buffers. The caller
    /// finishes (Scheduler::Finish) before Compare reads them.
    void CopyPair(ScratchPair& pair);

    /// After the finish: compares the host copies and accumulates the result under `ps_hash`.
    /// Prints the per-program summary once per BB_SHADER_V2_VERIFY_FRAMES frames with a draw.
    void Compare(u64 ps_hash, ScratchPair& pair);

    /// The accumulated per-program result (also printed at each summary).
    void Summary();

private:
    struct Stat {
        u64 draws = 0;
        u64 pixels = 0;  ///< differing pixels, summed over draws
        u64 total = 0;   ///< compared pixels, summed over draws
        u64 max_code = 0; ///< largest integer-code delta (unorm/snorm formats)
        double max_float = 0.0; ///< largest component delta (float formats)
        vk::Format format = vk::Format::eUndefined;
        u32 width = 0;
        u32 height = 0;
    };

    const Instance& instance;
    Scheduler& scheduler;
    std::vector<std::unique_ptr<ScratchPair>> pairs;
    std::unordered_map<u64, Stat> stats;
    u64 draws = 0;
    u64 frames = 0;
    u64 printed_frame = ~0ull;
    u32 frames_per_summary = 1;
    bool debug_texels = false; ///< BB_SHADER_V2_VERIFY_DUMP: print the first differing texels
};

} // namespace Vulkan::ShaderV2
