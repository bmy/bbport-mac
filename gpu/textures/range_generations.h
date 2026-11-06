// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: how often the images over an address range changed — the validity of memoized texture
// lookups (a T# resolves to the same image while nothing was registered or unregistered over
// its memory). One counter per 256 KiB granule (hashed into a fixed table: a collision only
// invalidates more than needed); a range's generation is the sum of its granules' counters,
// which only grow, so it changes whenever any of them does.
//
// It replaces the one registry-wide counter the memos used: any new image anywhere (streaming)
// emptied every texture set (inFAMOUS on a Steam Deck: a third of its set misses).
// BB_RANGE_GENERATIONS=0: the registry-wide counter again.
//
// Only the v2 binder's memos use these; the old path keeps the registry-wide counter. Tracking
// is off unless BB_SHADER_V2 selects v2, so the default path pays one predicted branch at
// register/unregister/upload and no granule walk.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>

#include "common/types.h"
#include "shim/bb_env.h"

namespace VideoCore {

class RangeGenerations {
public:
    static constexpr u32 GranuleShift = 18;
    /// Ranges over more granules than this (huge images) take the registry-wide counter.
    static constexpr u64 MaxGranules = 64;

    /// BB_SHADER_V2=on/verify: the modes whose binder keeps its memo in these generations.
    [[nodiscard]] static bool V2Active() {
        static const bool on = [] {
            const char* mode = bb_env("BB_SHADER_V2");
            return mode != nullptr &&
                   (std::strcmp(mode, "on") == 0 || std::strcmp(mode, "verify") == 0);
        }();
        return on;
    }

    /// The images over [address, address + size) changed (registered, unregistered, their views).
    void Bump(VAddr address, u64 size) {
        wide.fetch_add(1, std::memory_order_relaxed);
        if (!Enabled()) {
            return; // Of() reads the registry-wide counter
        }
        const u64 first = address >> GranuleShift, last = (address + std::max<u64>(size, 1) - 1) >> GranuleShift;
        const u64 count = std::min<u64>(last - first + 1, Counters);
        for (u64 g = first; g < first + count; ++g) {
            counters[Slot(g)].fetch_add(1, std::memory_order_relaxed);
        }
    }

    /// The generation of [address, address + size): equal while no image over it changed.
    [[nodiscard]] u64 Of(VAddr address, u64 size) const {
        if (!Enabled()) {
            return wide.load(std::memory_order_relaxed);
        }
        const u64 first = address >> GranuleShift, last = (address + std::max<u64>(size, 1) - 1) >> GranuleShift;
        if (last - first >= MaxGranules) {
            return wide.load(std::memory_order_relaxed) | (u64{1} << 63);
        }
        u64 sum = 0;
        for (u64 g = first; g <= last; ++g) {
            sum += counters[Slot(g)].load(std::memory_order_relaxed);
        }
        return sum;
    }

    [[nodiscard]] static bool Enabled() {
        static const bool on = !bb_env_off("BB_RANGE_GENERATIONS");
        return on;
    }

private:
    static constexpr u64 Counters = u64{1} << 14;
    static u64 Slot(u64 granule) {
        return (granule * 0x9E3779B97F4A7C15ull) >> (64 - 14);
    }

    std::array<std::atomic<u32>, Counters> counters{};
    std::atomic<u64> wide{0};
};

} // namespace VideoCore
