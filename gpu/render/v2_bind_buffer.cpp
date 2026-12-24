// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, render slice: the read-only V# buffers a plan binds. The module addresses
// its own storage buffer from the sharp's base address (spirv_memory.cpp BufferAddress), so the
// descriptor must start exactly there; the old path binds the constant-ring copy when stage A
// made one (buffer renaming) and the BufferCache range otherwise. This binder reproduces that
// choice and reports the sub-alignment bytes through PushData::buf_offsets where the old stage
// cannot collide with them.
#include "render/raster_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>

#include "buffers/buffer_cache.h"
#include "memory/dirty_tracker.h"
#include "render/pipeline.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "render/v2_set_skip.h"
#include "shim/bbport_guest_memory.h"
#include "shader/v2/plan/plan.h"
#include "vulkan/instance.h"

namespace Vulkan {
namespace {

/// The same V# bound by the next draw (an object's palette, a program's argument buffer) resolves
/// through the same ObtainBuffer answer. The descriptor is remembered while the guest bytes and
/// the residency mapping are unchanged; a new submission starts over (the stream ring, the
/// residency housekeeping and the packet's first binding are the cache's own fresh start).
struct BufferMemo {
    Gcn::Buffer sharp{};
    u64 size = 0;
    const VideoCore::Buffer* buffer = nullptr;
    u64 offset = 0;
    u64 epoch = 0;
    u64 generation = 0;
    u64 tick = 0;
    bool valid = false;
};

constexpr u32 BufferMemoSlots = 512;

u64 MixBinding(u64 h, u64 v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h * 0xFF51AFD7ED558CCDull;
}

BufferMemo& BufferMemoSlot(const Gcn::Buffer& sharp) {
    // On the heap: see ImageMemoSlot. Static TLS comes out of every guest thread's stack.
    static thread_local std::unique_ptr<std::array<BufferMemo, BufferMemoSlots>> slots;
    if (!slots) {
        slots = std::make_unique<std::array<BufferMemo, BufferMemoSlots>>();
    }
    return (*slots)[(sharp.base_address >> 4) & (BufferMemoSlots - 1)];
}

/// Whether this stage may use Shader::PushData::buf_offsets for its v2 buffer slots. The old
/// backend indexes the same array by its own buffer binding, so a nonzero v2 offset could land
/// in an old stage's entry: allowed only when every other stage of the draw is v2 too or binds
/// no guest buffer.
bool V2OffsetsExclusive(const Pipeline& pipeline, const Shader::Info& stage) {
    for (const Shader::Info* other : pipeline.GetStages()) {
        if (other == nullptr || other == &stage) {
            continue;
        }
        if ((pipeline.V2Stages() & (1u << u32(other->sw_stage))) != 0) {
            continue;
        }
        if (!other->buffers.empty()) {
            return false;
        }
    }
    return true;
}

} // namespace

void Rasterizer::BindV2Buffer(const Pipeline& pipeline, const Shader::Info& stage, std::span<const u32> flat,
                              const ShaderV2::DescriptorBinding& resource,
                              u32& set_write_index, const PreparedStage* prepared,
                              DrawBindingContext& ctx) {
    auto& set_writes = ctx.set_writes;
    auto& buffer_infos = ctx.buffer_infos;
    // Only the V#'s own four words are read: the rest is not initialized (the hot path).
    std::array<u32, 8> dwords;
    bool readable = true;
    if (resource.table_mask != 0) {
        // The v2-tables slice: a V#/T#/S# stored in a guest constant table is read through the
        // user-data pointer, exactly as the old SRT walker read it. A descriptor whose words
        // cannot be read binds null below.
        readable = V2BindTables::Resolve(resource, flat, dwords);
    } else {
        // The hook6 slice: a V# held in the flattened user data or built from immediate bits.
        for (u32 i = 0; i < resource.dwords && i < dwords.size(); ++i) {
            if (resource.source[i] == ShaderV2::DescriptorBinding::FlatNone) {
                dwords[i] = resource.immediate[i];
            } else if (resource.source[i] < flat.size()) {
                dwords[i] = flat[resource.source[i]];
            } else {
                readable = false;
            }
        }
    }
    // A read V# from the plan: the module addresses its own storage buffer from the sharp's
    // base address (spirv_memory.cpp BufferAddress), so the descriptor must start exactly
    // there. The old path binds a small read-only range from the constant ring when stage A
    // copied it there (buffer renaming: the guest bytes may already hold the next draw's
    // values), otherwise from the BufferCache. Both are reproduced here: the ring slice already
    // starts at the base, and ObtainBuffer's descriptor must too.
    Gcn::Buffer sharp{};
    std::memcpy(&sharp, dwords.data(),
                std::min(sizeof(sharp), size_t(resource.dwords) * sizeof(u32)));
    // The old path's BufferResource of this V#: it carries the cache flags (a texel buffer) and
    // the ring index the v2 plan does not have. The prepared stage's sharps are the same words
    // read by a worker from this draw's flattened user data (validated by TryPreparedPipeline),
    // so a prepared draw skips the guest read per buffer.
    u32 buffer_index = ~0u;
    const Shader::BufferResource* buffer_desc = nullptr;
    const bool prepared_sharps =
        prepared != nullptr && prepared->buffer_sharps != nullptr &&
        prepared->num_buffers == stage.buffers.size();
    for (u32 i = 0; i < stage.buffers.size(); ++i) {
        const auto& candidate = stage.buffers[i];
        if (candidate.IsSpecial()) {
            continue;
        }
        const Gcn::Buffer candidate_sharp =
            prepared_sharps ? prepared->buffer_sharps[i] : candidate.GetSharp(stage);
        if (std::memcmp(&candidate_sharp, &sharp, sizeof(sharp)) == 0) {
            buffer_index = i;
            buffer_desc = &candidate;
            break;
        }
    }
    const VAddr address = readable ? VAddr(sharp.base_address) : 0;
    const u64 size = readable ? memory->ClampRangeSize(address, sharp.GetSize()) : 0;
    // Stage A copied a small read-only buffer into the ring, and the old path binds that copy
    // (renaming: the guest bytes may be the next draw's already). Fall back to the guest range
    // the way BindGuestBuffer does, with its cache flags.
    const RingBinding* ring =
        buffer_index != ~0u ? FindRingBinding(stage, buffer_index) : nullptr;
    if (ring == nullptr && address != 0) {
        ring = FindRingBinding(stage, address);
    }
    // BB_SHADER_V2_BUFFER_LOG=<pgm hash|all>: which V# the module sees and whether the bind
    // comes from the ring.
    static const u64 buffer_log = u64(bb_env_int("BB_SHADER_V2_BUFFER_LOG", 0));
    static const bool buffer_log_all = [] {
        const char* value = bb_env("BB_SHADER_V2_BUFFER_LOG");
        return value != nullptr && std::strcmp(value, "all") == 0;
    }();
    if (buffer_log_all || buffer_log == stage.pgm_hash) {
        static std::atomic<u32> told{0};
        if (told.fetch_add(1) < 16) {
            std::printf("V2 buffer %016llx: %#llx nrec %u stride %u swz %u/%u elem %u idx %u "
                        "tid %u dfmt %u nfmt %u type %u (%s)\n",
                        (unsigned long long)stage.pgm_hash,
                        (unsigned long long)sharp.base_address, sharp.num_records,
                        u32(sharp.stride), u32(sharp.cache_swizzle),
                        u32(sharp.swizzle_enable), u32(sharp.element_size),
                        u32(sharp.index_stride), u32(sharp.add_tid_enable),
                        u32(sharp.data_format), u32(sharp.num_format), u32(sharp.type),
                        ring != nullptr ? "ring" : "range");
        }
    }
    u64 resolved = 0;
    if (ring != nullptr) {
        // The same slice the old path's BindBuffers binds for this buffer; no bound_buffers
        // entry or barrier, as there.
        buffer_infos.emplace_back(RingHandle(ring->ring), ring->offset, ring->size);
        if (V2SetSkip::CensusEnabled()) {
            // A ring copy is identified by its ring slot and extent: stage A's copy decides
            // what the GPU reads, not the V# words alone.
            const u64 h = MixBinding(1, ring->ring);
            resolved = MixBinding(MixBinding(h, ring->offset), ring->size);
        }
        if (V2SetSkip::SkipEnabled()) {
            V2SetSkip::NoteBufferUse(u32(stage.sw_stage), nullptr, 0, 0, address, 0, 0, 0,
                                     ring->ring, ring->offset, ring->size, buffer_index,
                                     resource.offset_index, 0, false, false);
        }
    } else {
        const bool is_written = buffer_desc != nullptr && buffer_desc->is_written;
        const bool is_texel = buffer_desc != nullptr && buffer_desc->is_formatted;
        const u64 alignment = instance.StorageMinAlignment();
        const VideoCore::Buffer* buffer = nullptr;
        u64 offset = 0;
        u64 adjust = 0;
        bool buffer_reusable = false;
        if (address != 0 && size != 0) {
            auto& memo = BufferMemoSlot(sharp);
            const u64 tick = scheduler.CurrentTick();
            const u64 epoch = BbMem::cpu_change_epoch.load(std::memory_order_acquire);
            const u64 generation = buffer_cache.BindingGeneration();
            // Only a stream copy is memoized: ObtainBuffer's other answer can be a VRAM write
            // shadow or a layer mirror whose lifetime the residency generation alone does not
            // describe, while the stream path holds no housekeeping to skip.
            const bool reusable = !is_written && !is_texel && !BbGuestMemory::LayerMemory();
            if (reusable && memo.valid && memo.tick == tick && memo.epoch == epoch &&
                memo.generation == generation && memo.size == size &&
                std::memcmp(&memo.sharp, &sharp, sizeof(sharp)) == 0 &&
                !buffer_cache.IsRegionGpuModified(address, size)) {
                buffer = memo.buffer;
                offset = memo.offset;
                buffer_reusable = true;
            } else {
                std::tie(buffer, offset) = buffer_cache.ObtainBuffer(
                    address, u32(size), is_written, is_texel);
                const u64 offset_aligned = Common::AlignDown(offset, alignment);
                adjust = offset - offset_aligned;
                // Only a descriptor that needs no push-constant offset is reused (that depends
                // on the draw's other stages, not on the V#).
                if (reusable && adjust == 0 && buffer == &buffer_cache.GetStreamBuffer()) {
                    memo = {sharp, size, buffer, offset, epoch, generation, tick, true};
                    buffer_reusable = true;
                } else {
                    memo.valid = false;
                }
            }
        }
        const u64 offset_aligned = Common::AlignDown(offset, alignment);
        // The module adds PushData::buf_offsets[slot] to every address (spirv_memory.cpp
        // BufferAddress), the way the old backend's DefineBufferProperties does, so the
        // descriptor can start at the alignment. A mixed pair's old stage writes the same bytes
        // by its own buffer index; a nonzero offset is only passed when no old stage of this
        // draw binds buffers.
        const bool offset_ok = adjust == 0 || V2OffsetsExclusive(pipeline, stage);
        if (buffer != nullptr && offset_ok) {
            // The module reads the same stage-split index (spirv_interface.cpp BufferOffset):
            // a vertex stage counts down from NUM_BUFFERS - 1 like the old backend's slots.
            ctx.push_data.AddOffset(resource.offset_index, u32(adjust));
            // The old path's descriptor: min(size + adjust, buffer->SizeBytes() -
            // offset_aligned). No 1 MiB cap: a larger range binds like any other.
            buffer_infos.emplace_back(
                buffer->Handle(), offset_aligned,
                std::min<u64>(size + adjust, buffer->SizeBytes() - offset_aligned));
            ctx.bound_buffers.emplace_back(buffer, offset, size, false, address);
            if (InPlaceReads::Enabled()) {
                InPlaceReads::Note(address, size, scheduler.CurrentTick(), stage.pgm_hash, 0);
            }
            ctx.needs_barrier |=
                runtime.IsBufferAccessed(buffer, offset, size, false) ||
                runtime.PagedReadNeedsBarrier(address, size);
        } else {
            // Bind null like an empty V# and say so once (no buffer, or a mixed pair where the
            // offset cannot be passed).
            static std::atomic<u32> told{0};
            if (told.fetch_add(1) < 8) {
                std::printf("V2 buffer: %#llx+%llu bound null "
                            "(offset %llu, alignment %llu, %s)\n",
                            (unsigned long long)address, (unsigned long long)size,
                            (unsigned long long)offset, (unsigned long long)alignment,
                            buffer != nullptr ? "mixed pair" : "no buffer");
            }
            buffer_infos.emplace_back(VK_NULL_HANDLE, 0, vk::DeviceSize(VK_WHOLE_SIZE));
        }
        if (V2SetSkip::CensusEnabled()) {
            // The same V# words can still resolve elsewhere (a new residency generation, a
            // cached stream copy): the census counts a V# only when its binding is the same too.
            u64 h = MixBinding(buffer != nullptr ? 2 : 3,
                               u64(reinterpret_cast<uintptr_t>(buffer)));
            h = MixBinding(h, offset);
            h = MixBinding(h, size);
            h = MixBinding(h, u64(is_written) | (u64(is_texel) << 1));
            h = MixBinding(h, scheduler.CurrentTick());
            h = MixBinding(h, BbMem::cpu_change_epoch.load(std::memory_order_acquire));
            h = MixBinding(h, buffer_cache.BindingGeneration());
            resolved = h;
        }
        if (V2SetSkip::SkipEnabled()) {
            V2SetSkip::NoteBufferUse(u32(stage.sw_stage), buffer, offset, size, address,
                                     scheduler.CurrentTick(),
                                     BbMem::cpu_change_epoch.load(std::memory_order_acquire),
                                     buffer_cache.BindingGeneration(), ~0u, 0, 0, buffer_index,
                                     resource.offset_index, u8(adjust),
                                     buffer != nullptr && offset_ok, buffer_reusable);
        }
    }
    if (V2SetSkip::CensusEnabled() || V2SetSkip::SkipEnabled()) {
        V2SetSkip::NoteDescriptor(
            u32(stage.sw_stage), V2SetSkip::SlotKind::StorageBuffer, resource.binding, readable,
            std::span<const u32>{dwords.data(), std::min<u32>(resource.dwords, 8)},
            resource.table_mask != 0, resolved);
    }
    set_writes[set_write_index++] = vk::WriteDescriptorSet{
        .dstBinding = resource.binding,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eStorageBuffer,
        .pBufferInfo = &buffer_infos.back(),
    };
}

} // namespace Vulkan
