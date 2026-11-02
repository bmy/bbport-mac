// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: see vram_pressure.h. One timestamp and one request flag, shared by the buffer and image
// allocators, the texture collector, the maintenance pass and the layer's copies.
#include "buffers/vram_pressure.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

#include "bbport_toggles.h"
#include "shim/bb_env.h"
#include "textures/texture_cache.h"

namespace VideoCore::VramPressure {

namespace {
std::atomic<std::uint32_t> oom_second{0};
std::atomic<std::uint64_t> fallback_bytes{0};
std::atomic<bool> yield_requested{false};
} // namespace

bool FallbackEnabled() {
    static const bool on = !bb_env_off("BB_VRAM_FALLBACK");
    return on;
}

void NoteOutOfMemory() {
    oom_second.store(BbStats::coarse_second.load(std::memory_order_relaxed),
                     std::memory_order_release);
    yield_requested.store(true, std::memory_order_release);
    TextureCache::NoteVramShort();
}

bool RecentlyExhausted(std::uint32_t seconds) {
    const std::uint32_t now = BbStats::coarse_second.load(std::memory_order_relaxed);
    const std::uint32_t at = oom_second.load(std::memory_order_acquire);
    return at != 0 && now >= at && now - at < seconds;
}

bool TakeYieldRequest() {
    return yield_requested.exchange(false, std::memory_order_acq_rel);
}

bool TestFull(std::uint64_t bytes) {
    static const std::uint64_t limit = [] {
        const char* env = bb_env("BB_VRAM_ALLOC_LIMIT_MB");
        return env && *env ? std::uint64_t(std::strtoull(env, nullptr, 10)) << 20 : 0;
    }();
    if (limit == 0) {
        return false;
    }
    const std::uint64_t live = BbStats::device_alloc_bytes.load(std::memory_order_relaxed) -
                               BbStats::device_free_bytes.load(std::memory_order_relaxed);
    return live + bytes > limit;
}

std::uint64_t FallbackBytes() {
    return fallback_bytes.load(std::memory_order_relaxed);
}

void NoteFallback(std::uint64_t bytes) {
    fallback_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

} // namespace VideoCore::VramPressure
