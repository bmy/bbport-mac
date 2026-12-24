// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: how much of the driver's VRAM the layer's copies may take, and when an allocation that
// ran out asks the caches for room. Pure arithmetic, so tests run without Vulkan.
#pragma once

#include <algorithm>
#include <cstdint>

namespace VideoCore::VramBudget {

/// BB_MIRROR_ALLOC_PERCENT, default 0: no percentage cap on any card, as before. The percentage
/// is a manual A/B (e.g. 90 on a 4 GB card); after an allocation actually ran out of VRAM the
/// reactive path (VramPressure::RecentlyExhausted) pauses new copies without capping the rest.
/// `forced` is -1 when the variable is unset.
inline std::uint64_t MirrorAllocPercent(std::uint64_t total_budget, std::int64_t forced) {
    (void)total_budget;
    return forced >= 0 ? std::uint64_t(forced) : 0;
}

/// Whether a new mirror of `size` bytes fits: the driver's usage of the device heaps (`live`,
/// retired copies and queued frees included) plus it, under `percent` of the driver's current
/// budget. percent 0: no check.
inline bool MirrorFits(std::uint64_t live, std::uint64_t size, std::uint64_t budget,
                       std::uint64_t percent) {
    if (percent == 0 || budget == 0) {
        return true;
    }
    return live + size <= budget / 100 * percent;
}

/// The largest mirror one allocation may grow to: a sixteenth of the port's usable VRAM budget,
/// at least 128 MiB and at most 2 GiB (about 448 MiB on an 8 GB card, whose budget keeps 1/8 for
/// the system). BB_MIRROR_MAX_MB overrides it in MiB; 0 there means no cap. A mirror is a merged
/// run of loaded blocks: without a cap a loader appending blocks in any order grew one mirror
/// 448 -> 576 -> 640 MiB within a frame (2026-10-29).
inline std::uint64_t MirrorMaxBytes(std::uint64_t total_budget, std::int64_t forced_mb) {
    if (forced_mb >= 0) {
        return std::uint64_t(forced_mb) << 20;
    }
    if (total_budget == 0) {
        return 0; // unknown budget: no cap
    }
    return std::clamp<std::uint64_t>(total_budget / 16, std::uint64_t{128} << 20,
                                     std::uint64_t{2} << 30);
}

/// `proposed_hi` capped so that a mirror starting at `lo` is at most `max_bytes` (same unit as
/// the block arguments) big; a run whose own end (`hi`) is past the cap stays whole: splitting a
/// promotion run is not done here. max_bytes 0: no cap.
inline std::uint64_t MirrorGrowthCap(std::uint64_t lo, std::uint64_t hi,
                                     std::uint64_t proposed_hi, std::uint64_t max_bytes) {
    if (max_bytes == 0) {
        return proposed_hi;
    }
    const std::uint64_t cap = max_bytes > ~lo ? ~std::uint64_t{0} : lo + max_bytes;
    return std::max(hi, std::min(proposed_hi, cap));
}

/// No new mirror after one found no room in VRAM until the frame count reaches `next_frame`:
/// the promotion runs stay candidates meanwhile and are read in place, so a full card does not
/// get a failed driver allocation every frame. The wait doubles on repeated failures (30 frames,
/// then 60, ... up to 300: about 0.5-5 s at 60 FPS) and resets once a mirror is made or reused.
/// Pure state, tested without Vulkan.
struct MirrorRetry {
    static constexpr std::uint32_t DefaultBaseFrames = 30;
    static constexpr std::uint32_t DefaultMaxFrames = 300;
    std::uint64_t next_frame = 0;
    std::uint32_t delay_frames = 0;

    [[nodiscard]] bool Blocked(std::uint64_t frame) const {
        return frame < next_frame;
    }
    void Succeeded() {
        next_frame = 0;
        delay_frames = 0;
    }
    void Failed(std::uint64_t frame, std::uint32_t base_frames = DefaultBaseFrames,
                std::uint32_t max_frames = DefaultMaxFrames) {
        const std::uint32_t base = std::max(base_frames, 1u);
        const std::uint32_t cap = std::max(max_frames, base);
        delay_frames = delay_frames == 0 ? base : std::min(delay_frames * 2, cap);
        next_frame = frame + delay_frames;
    }
};

} // namespace VideoCore::VramBudget
