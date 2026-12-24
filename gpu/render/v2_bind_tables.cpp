// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, render slice: the plan's table descriptors (a V#/T#/S# stored in a
// constant table in guest memory) at bind time. Only the descriptor's few dwords are read, from
// ordinary guest direct memory the game wrote, exactly as the old SRT walker reads them; this is
// not a VRAM or constant-ring read.
#include "render/v2_bind_tables.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace Vulkan::V2BindTables {

// The runtime's map of guest memory: a stale table pointer must not fault the render thread.
extern "C" int runtime_memory_is_mapped(uintptr_t address, uint64_t size);

namespace {

// Guest virtual addresses are 48-bit (the old path's ReadUdReg masks the same bits).
constexpr u64 AddressMask = 0xFFFFFFFFFFFFull;

void NoteUnreadable(VAddr address, u32 bytes) {
    static std::atomic<u32> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
        std::printf("V2 table: descriptor %#llx+%u is not mapped; binding an empty one\n",
                    static_cast<unsigned long long>(address), bytes);
    }
}

} // namespace

void Snapshot(VAddr address, u32 bytes, std::span<u32> out) {
    address &= AddressMask;
    const u32 words = bytes / sizeof(u32);
    if (address != 0 && runtime_memory_is_mapped(address, bytes)) {
        std::memcpy(out.data(), reinterpret_cast<const void*>(address), bytes);
        return;
    }
    // Word by word, like the walker's per-load fault handling: mapped words are copied, the
    // others read as zero. A null or stale table pointer therefore yields the same zeros the
    // old path's handler supplies, not a host fault.
    for (u32 i = 0; i < words; ++i) {
        u32 value = 0;
        const VAddr word = address + VAddr(i) * sizeof(u32);
        if (word != 0 && runtime_memory_is_mapped(word, sizeof(value))) {
            std::memcpy(&value, reinterpret_cast<const void*>(word), sizeof(value));
        }
        out[i] = value;
    }
}

bool Resolve(const ShaderV2::DescriptorBinding& binding, std::span<const u32> flat,
             std::array<u32, 8>& dwords) {
    // All table words of one descriptor are addressed through the same SGPR pair; a descriptor
    // assembled from two different tables would have been refused by the trace.
    VAddr table = 0;
    bool have_table = false;
    bool readable = true;
    u32 first = ~0u;
    u32 last = 0;
    for (u32 i = 0; i < binding.dwords && i < 8; ++i) {
        if ((binding.table_mask & (1u << i)) == 0) {
            continue;
        }
        if (!have_table) {
            const u32 root = binding.source[i];
            if (root + 1 >= flat.size()) {
                readable = false;
                continue;
            }
            table = (u64(flat[root]) | (u64(flat[root + 1]) << 32)) & AddressMask;
            have_table = true;
        }
        first = std::min(first, binding.table_offset[i]);
        last = std::max(last, binding.table_offset[i] + u32(sizeof(u32)));
    }
    // A null table is what the old path reads as zeros; an unmapped one faults there and the
    // fault handler supplies zero for that load. Here both become an empty descriptor (the
    // caller binds null rather than a descriptor built from zeros).
    bool range_ok = have_table && table != 0;
    if (range_ok) {
        const u64 lo = table + first;
        const u64 hi = table + last;
        range_ok = lo >= table && hi > lo && runtime_memory_is_mapped(lo, hi - lo);
        if (!range_ok) {
            NoteUnreadable(table + first, last - first);
        }
    }
    for (u32 i = 0; i < binding.dwords && i < 8; ++i) {
        if ((binding.table_mask & (1u << i)) != 0) {
            if (!range_ok) {
                readable = false;
                continue;
            }
            std::memcpy(&dwords[i],
                        reinterpret_cast<const void*>(table + binding.table_offset[i]),
                        sizeof(u32));
        } else if (binding.source[i] == ShaderV2::DescriptorBinding::FlatNone) {
            dwords[i] = binding.immediate[i];
        } else if (binding.source[i] < flat.size()) {
            dwords[i] = flat[binding.source[i]];
        } else {
            readable = false;
        }
    }
    return readable;
}

} // namespace Vulkan::V2BindTables
