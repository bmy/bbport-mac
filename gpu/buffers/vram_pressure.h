// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: an allocation that ran out of VRAM does not stop the game at once. The caches are told
// (textures evict sooner, copies to VRAM wait), retired mirrors the GPU finished with are freed on
// the next maintenance pass (the GPU thread; an allocator may run on any thread), and the
// allocation is retried once — in system memory for a buffer or image. Only a second refusal, or a
// required resource with no fallback, stops the game.
#pragma once

#include <cstdint>

namespace VideoCore::VramPressure {

/// BB_VRAM_FALLBACK=0: an allocation out of VRAM fails as before (A/B).
bool FallbackEnabled();
/// A Vulkan allocation was refused for memory: the collector evicts sooner for 30 s, copies to
/// VRAM pause for a few seconds, and the next maintenance pass frees/reclaims room.
void NoteOutOfMemory();
bool RecentlyExhausted(std::uint32_t seconds = 5);
/// A maintenance pass (the GPU/recording thread) asked for room: frees retired mirrors and
/// demotes idle copies. Consumes the request; at most once a second.
bool TakeYieldRequest();
/// Diagnostics (BB_VRAM_ALLOC_LIMIT_MB): pretend a device-local allocation of `bytes` past this
/// much live device memory (fallbacks included) is out of VRAM, to exercise the fallback on a
/// larger card.
bool TestFull(std::uint64_t bytes);
/// Bytes of allocations that fell back to system memory (statistics/log).
std::uint64_t FallbackBytes();
void NoteFallback(std::uint64_t bytes);

} // namespace VideoCore::VramPressure
