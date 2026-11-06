// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, runtime binder: one v2 stage's plan descriptors. The old path's
// BindTextures is the reference for every variant: the T# is rebuilt from the flattened user
// data and turned into a view by ImageViewInfo (2D/array/cube/depth), the S# gets the edits
// the shader made plus the gather-LZ clone, and constant tables are copied at bind time (the
// old SRT walker's snapshot) rather than bound as live guest ranges.
#include "render/v2_bind_image.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "render/pipeline.h"
#include "render/raster_internal.h"
#include "render/shader_v2.h"
#include "shader/backend/bindings.h"
#include "render/v2_bind_tables.h"
#include "render/v2_set_skip.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/plan/sampler_edits.h"
#include "shim/bb_env.h"

namespace Vulkan::V2BindImage {

SamplerChoice PrepareSampler(u32 usage, u32 sampler_edits, Gcn::Sampler sharp, bool depth,
                             float extra_lod_bias) {
    sharp = GcnV2::Plan::ApplySamplerEdits(sharp, sampler_edits);
    const bool gather_lz = (usage & u32(GcnV2::Plan::UsageGatherLevelZero)) != 0;
    if (gather_lz) {
        // The lowering's four explicit-LOD samples are exact only with point taps at the texel
        // centres and the clone's own min/bias fields at zero (plan/sampler_edits.h).
        sharp = GcnV2::Plan::GatherLevelZeroSampler(sharp);
    }
    // The old path's BindSamplers passes the upscaler's scene bias to plain samplers only; the
    // clone's explicit Lod 0 must not move either.
    const bool keep_bias = !depth && !gather_lz;
    return SamplerChoice{sharp, keep_bias ? extra_lod_bias : 0.0f};
}

} // namespace Vulkan::V2BindImage

namespace Vulkan {

namespace {

/// BB_SHADER_V2=verify2: remember the real image/view/layout of every sampled descriptor, for
/// the first differing draw's dump. Off in every other mode.
bool Verify2RecordViews() {
    static const bool on = [] {
        const char* mode = bb_env("BB_SHADER_V2");
        return mode != nullptr && std::strcmp(mode, "verify2") == 0;
    }();
    return on;
}

/// BB_STREAM_STATS: which part of the v2 binder fills the stream ring (bytes per stage draw).
bool StreamStats() {
    static const bool on = bb_env_on("BB_STREAM_STATS");
    return on;
}

/// A sampled T# that resolved to the same image while nothing over its range changed: the
/// description, the image it found and the view are reused without the image-description cache
/// lookup and FindTexture. The generation and the image's own up-to-date state are rechecked on
/// every hit, so an upload or a new view still goes through the normal path.
struct ImageMemo {
    std::array<u64, 4> sharp{};
    u32 flags = 0;
    VideoCore::TextureCache::ImageDesc desc;
    VideoCore::ImageId raw_image_id{};
    VideoCore::ImageId bound_image_id{};
    VideoCore::TextureCache::ViewMemo view;
    u64 generation = 0;
    bool valid = false;
};

constexpr u32 ImageMemoSlots = 256;

ImageMemo& ImageMemoSlot(const Gcn::Image& sharp) {
    // On the heap: a thread_local array this large counts into static TLS, which is carved out
    // of the top of every guest thread's stack (64 KiB + margin); the audio thread then has no
    // room for its own HLE frames.
    static thread_local std::unique_ptr<std::array<ImageMemo, ImageMemoSlots>> slots;
    if (!slots) {
        slots = std::make_unique<std::array<ImageMemo, ImageMemoSlots>>();
    }
    return (*slots)[(sharp.Address() >> 6) & (ImageMemoSlots - 1)];
}

/// The flattened user data of a stage repeats from one draw to the next far more often than the
/// draw does (a program's table pointers and constants stay put while objects change). The copy
/// into the stream ring is skipped while the words are identical: an offset mapped in this
/// submission cannot be handed out again before the submission completes (StreamBuffer sections
/// remember the tick), so the descriptor may keep pointing at it.
struct FlatMemo {
    u64 tick = 0;
    u32 stage = ~0u;
    u32 size = 0;
    u64 offset = 0;
    std::vector<u32> words;
};

FlatMemo& FlatMemoSlot(u32 stage_index) {
    static thread_local std::array<FlatMemo, Shader::MaxStageTypes> slots;
    return slots[stage_index];
}

/// A descriptor whose words lie in the flattened user data or in immediate bits: the same reads
/// V2BindTables::Resolve makes for that case, without scanning for a table pointer. Every word of
/// the sharp is written, so the caller does not have to zero the array first.
bool ResolveFlat(const ShaderV2::DescriptorBinding& binding, std::span<const u32> flat,
                 std::array<u32, 8>& dwords) {
    bool readable = true;
    for (u32 i = 0; i < binding.dwords && i < dwords.size(); ++i) {
        if (binding.source[i] == ShaderV2::DescriptorBinding::FlatNone) {
            dwords[i] = binding.immediate[i];
        } else if (binding.source[i] < flat.size()) {
            dwords[i] = flat[binding.source[i]];
        } else {
            dwords[i] = 0;
            readable = false;
        }
    }
    return readable;
}

} // namespace

Rasterizer::V2FlatBinding Rasterizer::PrepareV2Flat(const Shader::Info& stage, u32 stage_index) {
    // The v2 ABI: what is not a packed SGPR (the flattened SRT record) stays in a storage buffer
    // at the stage's own binding, copied per draw into the stream buffer like the old backend's
    // Flatbuf resource. A module whose slots cover every read never names it.
    const auto flat = stage.FlatUserData();
    V2SetSkip::StageBegin(stage_index, stage.pgm_hash, flat);
    // At least the SGPR word the module may index, zero-filled: a descriptor range of zero
    // bytes is not a valid storage buffer.
    std::array<u32, Shader::NUM_USER_DATA_REGS> padded;
    const u32* data = flat.data();
    size_t words = flat.size();
    if (words < padded.size()) {
        std::ranges::copy(flat, padded.begin());
        // Only the words the stage did not supply need zeros: the full array was cleared on
        // every draw before (the binder's memset).
        std::fill(padded.begin() + words, padded.end(), 0u);
        data = padded.data();
        words = padded.size();
    }
    const u32 size = u32(words * sizeof(u32));
    auto& stream = buffer_cache.GetStreamBuffer();
    auto& flat_memo = FlatMemoSlot(stage_index);
    const u64 tick = scheduler.CurrentTick();
    bool flat_copied = false;
    const u64 offset = [&] {
        BB_SECTION(V2Flat);
        if (flat_memo.tick == tick && flat_memo.stage == stage_index &&
            flat_memo.size == size && flat_memo.words.size() == words &&
            std::memcmp(flat_memo.words.data(), data, size) == 0) {
            return flat_memo.offset;
        }
        const u64 copied = stream.Copy(data, size, instance.StorageMinAlignment());
        flat_memo.tick = tick;
        flat_memo.stage = stage_index;
        flat_memo.size = size;
        flat_memo.offset = copied;
        if (flat_memo.words.size() != words) {
            flat_memo.words.resize(words);
        }
        std::memcpy(flat_memo.words.data(), data, size);
        flat_copied = true;
        return copied;
    }();
    if (StreamStats() && flat_copied) {
        BbStats::v2_flat_bytes.fetch_add(size, std::memory_order_relaxed);
    }
    return {stream.Handle(), offset, size};
}

void Rasterizer::BindV2Descriptors(const Pipeline& pipeline, const Shader::Info& stage, u32 stage_index,
                                   std::span<const ShaderV2::DescriptorBinding> descriptors,
                                   Shader::Backend::Bindings& binding, Shader::PushData& push_data,
                                   bool& uses_dma, u32& write_index, const PreparedStage* prepared,
                                   DrawBindingContext& ctx) {
    auto& set_writes = ctx.set_writes;
    auto& buffer_infos = ctx.buffer_infos;
    auto& image_infos = ctx.image_infos;
    const u32 image_begin = image_infos.size();
    const u32 buffer_begin = buffer_infos.size();
    const u32 write_begin = write_index;
    const auto flat = stage.FlatUserData();

    // Everything this stage can append, reserved once before the two resize() calls: the flat
    // record, at most one table per user-data register and one write per plan descriptor. A
    // resize that grows the vector moves the writes earlier stages appended (the memmove in the
    // draw cost profile), which the reserve makes impossible. The info arrays are
    // static_vectors: fixed capacity, they never reallocate.
    set_writes.reserve(set_writes.size() + 1 + descriptors.size() + Shader::NUM_USER_DATA_REGS);

    // The SGPR entry values the module reads are packed into PushData::ud_regs with the same
    // slot order its generator used (Info::ud_mask), so the push constant is one uniform load
    // per register instead of a storage-buffer read per invocation.
    stage.PushUd(binding, push_data);
    set_writes.resize(set_writes.size() + 1);
    const auto flat_binding = PrepareV2Flat(stage, stage_index);
    buffer_infos.emplace_back(flat_binding.buffer, flat_binding.offset, flat_binding.size);
    set_writes[write_index++] = vk::WriteDescriptorSet{
        .dstBinding = ShaderV2::UserDataBinding(stage_index),
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eStorageBuffer,
        .pBufferInfo = &buffer_infos.back(),
    };
    uses_dma |= stage.uses_dma;

    // A V# whose words live in a guest constant table is resolved at bind time (v2_bind_tables),
    // but the module also reads its V# word 1 at run time for an indexed access's stride
    // (spirv_memory.cpp BufferStride -> ConstantVar at AbiV2::ConstantTableBinding(root)). Bind
    // that stage's table range as the old SRT walker's flattened copy made the same word available.
    struct TableRange {
        u32 root;
        u32 bytes;
    };
    // Only [0, table_count) is read; the run fills each new slot before it is counted.
    std::array<TableRange, Shader::NUM_USER_DATA_REGS> tables;
    u32 table_count = 0;
    for (const auto& resource : descriptors) {
        if (resource.kind != ShaderV2::DescriptorKind::StorageBuffer) {
            continue;
        }
        for (u32 i = 0; i < resource.dwords && i < resource.source.size(); ++i) {
            if ((resource.table_mask & (1u << i)) == 0) {
                continue;
            }
            const u32 root = resource.source[i];
            if (root >= tables.size()) {
                continue;
            }
            const u32 end = resource.table_offset[i] + u32(sizeof(u32));
            u32 slot = 0;
            while (slot < table_count && tables[slot].root != root) {
                ++slot;
            }
            if (slot == table_count) {
                tables[table_count++] = {root, end};
            } else {
                tables[slot].bytes = std::max(tables[slot].bytes, end);
            }
        }
    }

    if (descriptors.empty()) {
        if (V2SetSkip::SkipEnabled()) {
            V2SetSkip::CaptureStage(stage_index, image_infos.data(), image_begin,
                                    image_infos.size() - image_begin, buffer_infos.data(),
                                    buffer_begin, buffer_infos.size() - buffer_begin, write_begin,
                                    set_writes.size() - write_begin, stage.uses_dma,
                                    u64(std::bit_cast<u32>(ctx.sampler_lod_bias)),
                                    ForceAnisoWanted(), Regs().ta_bc_base.Address<VAddr>());
        }
        return;
    }
    // The module's own sampled images and samplers: rebuild each sharp from the stage's
    // flattened user data (the same record the SSBO carries) and bind it at its Plan slot.
    image_infos.reserve(image_infos.size() + descriptors.size());
    set_writes.resize(set_writes.size() + descriptors.size() + table_count);
    for (u32 i = 0; i < table_count; ++i) {
        BB_SECTION(V2Table);
        const u32 root = tables[i].root;
        const u32 bytes = (tables[i].bytes + 3u) & ~3u;
        VAddr address = 0;
        if (root + 1 < flat.size()) {
            address = (VAddr(flat[root]) | (VAddr(flat[root + 1]) << 32)) & 0xFFFFFFFFFFFFull;
        }
        // The old path's SRT walker copies the table words the draw saw into the flat buffer;
        // binding the live guest range would let the GPU read a later draw's rewrite. The copy
        // goes straight into the stream ring: Snapshot fills every word, so no intermediate
        // zeroed buffer (two passes over the table) is needed.
        if (StreamStats()) {
            BbStats::v2_table_bytes.fetch_add(bytes, std::memory_order_relaxed);
            BbStats::v2_table_copies.fetch_add(1, std::memory_order_relaxed);
        }
        auto& table_stream = buffer_cache.GetStreamBuffer();
        const auto [mapped, table_stream_offset] =
            table_stream.Map(bytes, instance.StorageMinAlignment());
        ASSERT_MSG(mapped != nullptr, "v2 table: no room in the stream buffer");
        V2BindTables::Snapshot(address, bytes,
                               std::span<u32>{reinterpret_cast<u32*>(mapped),
                                              bytes / sizeof(u32)});
        table_stream.Commit();
        ctx.constant_table_infos.emplace_back(table_stream.Handle(), table_stream_offset, bytes);
        set_writes[write_index++] = vk::WriteDescriptorSet{
            .dstBinding = Shader::AbiV2::ConstantTableBinding(
                stage_index == u32(Shader::SwStage::Vertex), root),
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .pBufferInfo = &ctx.constant_table_infos.back(),
        };
    }
    for (const auto& resource : descriptors) {
        if (resource.kind == ShaderV2::DescriptorKind::Constants) {
            if (V2SetSkip::CensusEnabled()) {
                V2SetSkip::NoteOther(stage_index, V2SetSkip::SlotKind::Constants,
                                     resource.binding);
            }
            // The snapshot and the copy per draw were outside every section (the tables of the
            // V# path were not): BB_SECTIONS showed ~1.2 us per draw unaccounted in v2 bind.
            BB_SECTION(V2Table);
            // S_LOAD through a constant table: the pointer is the user-data SGPR pair at
            // `source[0]`, the module reads at the SMRD offsets from it (the plan traced them,
            // so the extent is known). The copy is the old SRT walker's snapshot at draw time;
            // a live guest range would change under a later draw's rewrite.
            const u32 root = resource.source[0];
            VAddr address = 0;
            if (root + 1 < flat.size()) {
                address = VAddr(flat[root]) | (VAddr(flat[root + 1]) << 32);
            }
            // The plan's offsets are dword aligned; the round keeps Copy and the snapshot the
            // same size if a traced offset ever is not.
            const u32 table_size =
                (resource.immediate[0] + u32(resource.dwords) * sizeof(u32) + 3u) & ~3u;
            // BB_SHADER_V2_TABLE_LIVE (experiment): bind the range the way the old path reads
            // it, through the buffer cache, so a GPU writer (compute, DMA) in this command buffer
            // is visible, instead of the CPU snapshot taken here.
            static const bool table_live = bb_env_on("BB_SHADER_V2_TABLE_LIVE") != 0;
            if (table_live && address != 0) {
                const u64 alignment = instance.StorageMinAlignment();
                const auto [live_buffer, live_offset] =
                    buffer_cache.ObtainBuffer(address, table_size, false, false);
                if (live_buffer != nullptr && live_offset % alignment == 0) {
                    // The descriptor starts exactly at the table, as the module expects.
                    buffer_infos.emplace_back(
                        live_buffer->Handle(), live_offset,
                        std::min<u64>(table_size, live_buffer->SizeBytes() - live_offset));
                    ctx.bound_buffers.emplace_back(live_buffer, live_offset, table_size, false,
                                                   address);
                    ctx.needs_barrier |=
                        runtime.IsBufferAccessed(live_buffer, live_offset, table_size, false) ||
                        runtime.PagedReadNeedsBarrier(address, table_size);
                    set_writes[write_index++] = vk::WriteDescriptorSet{
                        .dstBinding = resource.binding,
                        .dstArrayElement = 0,
                        .descriptorCount = 1,
                        .descriptorType = vk::DescriptorType::eStorageBuffer,
                        .pBufferInfo = &buffer_infos.back(),
                    };
                    static std::atomic<u32> live_notes{0};
                    if (live_notes.fetch_add(1, std::memory_order_relaxed) < 8) {
                        std::printf("V2 table live: %#llx+%u gpu-mod %d offset %llu\n",
                                    (unsigned long long)address, table_size,
                                    int(buffer_cache.IsRegionGpuModified(address, table_size)),
                                    (unsigned long long)live_offset);
                    }
                    continue;
                }
                if (live_buffer != nullptr) {
                    // The module reads table-relative offsets from the descriptor start, which
                    // must be storage-aligned: copy the live range into the stream buffer in
                    // command order (renaming); the copy carries whatever the GPU wrote before
                    // this draw.
                    auto& live_stream = buffer_cache.GetStreamBuffer();
                    if (const auto dst = live_stream.Reserve(table_size, alignment)) {
                        const vk::BufferCopy copy{.srcOffset = live_offset, .dstOffset = *dst,
                                                  .size = table_size};
                        runtime.CopyBuffer(live_buffer, &live_stream, std::span{&copy, 1});
                        buffer_infos.emplace_back(live_stream.Handle(), *dst, table_size);
                        set_writes[write_index++] = vk::WriteDescriptorSet{
                            .dstBinding = resource.binding,
                            .dstArrayElement = 0,
                            .descriptorCount = 1,
                            .descriptorType = vk::DescriptorType::eStorageBuffer,
                            .pBufferInfo = &buffer_infos.back(),
                        };
                        continue;
                    }
                }
            }
            if (StreamStats()) {
                BbStats::v2_table_bytes.fetch_add(table_size, std::memory_order_relaxed);
                BbStats::v2_table_copies.fetch_add(1, std::memory_order_relaxed);
            }
            auto& stream = buffer_cache.GetStreamBuffer();
            const auto [mapped, stream_offset] =
                stream.Map(table_size, instance.StorageMinAlignment());
            ASSERT_MSG(mapped != nullptr, "v2 table: no room in the stream buffer");
            V2BindTables::Snapshot(address, table_size,
                                   std::span<u32>{reinterpret_cast<u32*>(mapped),
                                                  table_size / sizeof(u32)});
            stream.Commit();
            buffer_infos.emplace_back(stream.Handle(), stream_offset, table_size);
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = resource.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .pBufferInfo = &buffer_infos.back(),
            };
            continue;
        }
        if (resource.kind == ShaderV2::DescriptorKind::GdsBuffer) {
            if (V2SetSkip::CensusEnabled()) {
                V2SetSkip::NoteOther(stage_index, V2SetSkip::SlotKind::Gds, resource.binding);
            }
            // The 64 KiB GDS window: append/consume index it from M0 without a V# base.
            BindV2GdsBuffer(resource, write_index, ctx);
            continue;
        }
        if (resource.kind == ShaderV2::DescriptorKind::StorageBuffer) {
            if (stage.hw_stage == Shader::HwStage::Compute) {
                // A dispatch's V# may be written; the compute slice tracks it like the old
                // compute path. The draw slice owns the read-only ring/BufferCache choice.
                BindV2ComputeBuffer(stage, flat, resource, write_index, ctx);
            } else {
                BB_SECTION(V2Buffer);
                BindV2Buffer(pipeline, stage, flat, resource, write_index, prepared, ctx);
            }
            continue;
        }
        BB_SECTION(V2Image);
        // Every word of the kind's sharp is written below (the plan fixes dwords at 8 for an
        // image, 4 for a sampler), so the array needs no zero fill on the hot path.
        std::array<u32, 8> dwords;
        // Table words (a V#/T#/S# in guest memory) are read through the user-data pointer as
        // the old SRT walker read them; the other words come from the flattened user data or
        // the immediate bits.
        bool readable = false;
        {
            BB_SECTION(V2Resolve);
            readable = resource.table_mask != 0 ? V2BindTables::Resolve(resource, flat, dwords)
                                                : ResolveFlat(resource, flat, dwords);
        }
        const bool depth = (resource.usage & u32(GcnV2::Plan::UsageCompare)) != 0;
        // The compute gate's store-only image: a storage image whose format comes from the guest
        // T# view (the module declares none). Atomics and sampled uses stay on the other kinds.
        const bool storage = resource.kind == ShaderV2::DescriptorKind::StorageImage;
        if (V2SetSkip::CensusEnabled() || V2SetSkip::SkipEnabled()) {
            const auto kind = resource.kind == ShaderV2::DescriptorKind::Sampler
                                  ? V2SetSkip::SlotKind::Sampler
                                  : storage ? V2SetSkip::SlotKind::StorageImage
                                            : V2SetSkip::SlotKind::Image;
            V2SetSkip::NoteDescriptor(
                stage_index, kind, resource.binding, readable,
                std::span<const u32>{dwords.data(), std::min<u32>(resource.dwords, 8)},
                resource.table_mask != 0, 0);
        }
        const vk::ImageLayout null_layout =
            storage ? vk::ImageLayout::eGeneral : vk::ImageLayout::eShaderReadOnlyOptimal;
        const vk::DescriptorType image_type =
            storage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage;
        if (resource.kind == ShaderV2::DescriptorKind::Sampler) {
            Gcn::Sampler sharp{};
            std::memcpy(&sharp, dwords.data(),
                        std::min(sizeof(sharp), size_t(resource.dwords) * sizeof(u32)));
            vk::Sampler sampler{};
            if (readable) {
                const auto choice = V2BindImage::PrepareSampler(
                    resource.usage, resource.sampler_edits, sharp, depth, ctx.sampler_lod_bias);
                sharp = choice.sharp;
                if (V2SetSkip::SkipEnabled()) {
                    // Before ForceAnisotropy: the replay redoes it, so a runtime BB_ANISO
                    // toggle cannot leave a stale sampler key behind.
                    V2SetSkip::NoteSamplerUse(stage_index, sharp, depth, choice.extra_lod_bias);
                }
                if (ForceAnisoWanted()) {
                    ForceAnisotropy(sharp, depth);
                }
                sampler = texture_cache.GetSampler(sharp, Regs().ta_bc_base, depth,
                                                   choice.extra_lod_bias);
            }
            image_infos.emplace_back(sampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
            if (Verify2RecordViews()) {
                ctx.NoteSampledSampler(sampler, sharp, resource.binding, depth);
            }
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = resource.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eSampler,
                .pImageInfo = &image_infos.back(),
            };
            continue;
        }
        Gcn::Image sharp{};
        std::memcpy(&sharp, dwords.data(), sizeof(sharp));
        if (!readable) {
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, null_layout);
            if (V2SetSkip::SkipEnabled()) {
                V2SetSkip::NoteImageUse(stage_index, {}, nullptr, 0, 0, 0, {}, false);
            }
            if (Verify2RecordViews()) {
                ctx.NoteSampledView({}, VK_NULL_HANDLE, null_layout,
                                nullptr);
            }
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = resource.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = image_type,
                .pImageInfo = &image_infos.back(),
            };
            continue;
        }
        Shader::ImageResource descriptor{};
        descriptor.is_depth = depth && !storage;
        descriptor.is_written = storage;
        descriptor.is_array = (resource.usage & u32(GcnV2::Plan::UsageArray)) != 0;
        // The native image, not a reduced scene proxy: the v2 module's view is the T# itself
        // and has no proxy-aware coordinate path.
        descriptor.needs_native = true;
        // A sharp that names no image (the old BindTextures' null descriptor: address 0, format
        // 0, unknown format or unmapped) is bound as a null view; ImageInfo would assert on the
        // zero format. The draw samples nothing either way.
        if (sharp.Address() == 0 || sharp.GetDataFmt() == Gcn::DataFormat::FormatInvalid ||
            !memory->IsValidGpuMapping(sharp.Address(), 0) ||
            !IsKnownFormat(sharp.GetDataFmt(), sharp.GetNumberFmt())) {
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, null_layout);
            if (V2SetSkip::SkipEnabled()) {
                // Keep the address: the mapping can appear between two draws without a word
                // change, and then the full path would bind a real image.
                V2SetSkip::NoteImageUse(stage_index, {}, nullptr, sharp.Address(), 0, 0, {}, false);
            }
            if (Verify2RecordViews()) {
                ctx.NoteSampledView({}, VK_NULL_HANDLE, null_layout,
                                nullptr);
            }
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = resource.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = image_type,
                .pImageInfo = &image_infos.back(),
            };
            continue;
        }
        const bool memo_enabled = !BbToggle::Disabled(BbToggle::TextureBindingMemo);
        auto& image_memo = ImageMemoSlot(sharp);
        const u32 image_flags = u32(descriptor.is_depth) | (u32(descriptor.is_array) << 1);
        // The T# words are compared against the memo in place: no 32-byte copy per descriptor,
        // the memo gets its copy only when it is refreshed. The range generation is checked
        // last, so a different T# hashing to the same slot does not pay the granule walk.
        bool from_memo =
            memo_enabled && !storage && image_memo.valid && image_memo.flags == image_flags &&
            std::memcmp(image_memo.sharp.data(), &sharp, sizeof(sharp)) == 0 &&
            image_memo.generation ==
                texture_cache.RangeGeneration(image_memo.desc.info.guest_address,
                                              image_memo.desc.info.guest_size);
        VideoCore::ImageId image_id{};
        const VideoCore::TextureCache::ImageDesc* desc = nullptr;
        bool desc_stable = false;
        // The v2 binder's own description: the old path's ImageDescCacheEntry and its memo rest
        // on the registry-wide generation, and an entry shared between the paths would mix the
        // two validity domains. The T# memo above already skips this on a repeated binding.
        VideoCore::TextureCache::ImageDesc own_desc;
        VAddr memo_address = 0;
        u64 memo_size = 0;
        u64 memo_generation = 0;
        const auto resolve = [&] {
            own_desc = VideoCore::TextureCache::ImageDesc{sharp, descriptor};
            memo_address = own_desc.info.guest_address;
            memo_size = own_desc.info.guest_size;
            memo_generation = texture_cache.RangeGeneration(memo_address, memo_size);
            VideoCore::ImageId resolved = texture_cache.FindImage(own_desc);
            // The generation after FindImage: a change in between makes the desc uncacheable.
            const u64 after_generation = texture_cache.RangeGeneration(memo_address, memo_size);
            desc_stable = memo_generation == after_generation;
            // FindImage corrects a desc (a view into a larger image, the texture-quality levels)
            // before it returns; the corrected copy is what the view is built from.
            desc = &own_desc;
            return resolved;
        };
        if (from_memo) {
            image_id = image_memo.raw_image_id;
            // FindImage's access tick: the memo skips the lookup, not the LRU stake (a texture
            // read every frame must not look idle to the collector/overlap resolver).
            texture_cache.MarkFound(image_id);
            desc = &image_memo.desc;
        } else {
            image_id = resolve();
        }
        // The same bookkeeping as BindTextures: an image sampled by this draw is marked bound,
        // so a color attachment of the same draw picks the feedback-loop layout and a reduced
        // pass leaves the image alone; a stencil image is read through its associated depth
        // image.
        const auto associate = [&](VideoCore::ImageId id) {
            if (const auto depth_image_id =
                    texture_cache.GetAssociatedDepth(texture_cache.GetImage(id))) {
                return depth_image_id;
            }
            return id;
        };
        VideoCore::ImageId raw_image_id = image_id;
        image_id = associate(raw_image_id);
        if (from_memo && image_id != image_memo.bound_image_id) {
            // The stencil's depth partner changed: the remembered view may not fit.
            from_memo = false;
            raw_image_id = resolve();
            image_id = associate(raw_image_id);
        }
        auto& image = texture_cache.GetImage(image_id);
        if (image.binding.is_bound) {
            image.binding.force_general |= descriptor.is_written;
        }
        image.binding.is_bound = 1u;
        ctx.bound_images.emplace_back(image_id);
        VideoCore::TextureCache::ViewMemo view_memo{};
        const bool reuse_view =
            from_memo && !storage && image.resident_level == 0 && image_memo.view.view_id &&
            image_memo.view.image_id == image_id && image_memo.view.backing == image.backing &&
            texture_cache.IsUpToDate(image_id);
        auto& view = reuse_view ? texture_cache.GetImageView(image_memo.view.view_id)
                                : texture_cache.FindTexture(image_id, *desc, &view_memo, true);
        ctx.needs_barrier |= TransitSampled(image, *desc, image.binding, storage);
        image.usage.texture |= !storage;
        image.usage.storage |= storage;
        if (desc_stable && !storage && image.resident_level == 0 && view_memo.view_id) {
            // Store only the generation that held before the description was resolved: an upload
            // in FindTexture (or a concurrent registration) moves it, and a stored generation
            // newer than the data would let the next draw match a memo built for older state.
            const u64 generation = texture_cache.RangeGeneration(memo_address, memo_size);
            if (generation == memo_generation) {
                std::array<u64, 4> sharp_key;
                std::memcpy(sharp_key.data(), &sharp, sizeof(sharp));
                image_memo = {sharp_key, image_flags, *desc, raw_image_id, image_id, view_memo,
                              generation, true};
            }
        }
        image_infos.emplace_back(VK_NULL_HANDLE, *view.image_view, image.backing->state.layout);
        if (V2SetSkip::SkipEnabled()) {
            // The image memo holds the T# range generation this bind validated (after
            // FindTexture, an upload or a new view would have bumped it). A bind that could not
            // stake the memo has no value the next draw could check: no reuse for the stage.
            const bool trackable =
                image_memo.valid && image.resident_level == 0 &&
                std::memcmp(image_memo.sharp.data(), &sharp, sizeof(sharp)) == 0;
            // A stencil T# resolves through its associated depth image; that association can
            // change without the T# words or the raw range generation changing, so such a stage
            // is not reused (the full path re-associates on every draw).
            if (trackable && raw_image_id == image_id) {
                V2SetSkip::NoteImageUse(stage_index, image_id, image.backing,
                                        desc->info.guest_address, desc->info.guest_size,
                                        image_memo.generation, desc->view_info.range, true);
            } else {
                V2SetSkip::MarkStageUnreusable(stage_index);
            }
        }
        if (Verify2RecordViews()) {
            ctx.NoteSampledView(image_id, *view.image_view, image.backing->state.layout, &image);
        }
        set_writes[write_index++] = vk::WriteDescriptorSet{
            .dstBinding = resource.binding,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = image_type,
            .pImageInfo = &image_infos.back(),
        };
    }
    if (V2SetSkip::SkipEnabled()) {
        V2SetSkip::CaptureStage(stage_index, image_infos.data(), image_begin,
                                image_infos.size() - image_begin, buffer_infos.data(),
                                buffer_begin, buffer_infos.size() - buffer_begin, write_begin,
                                set_writes.size() - write_begin, stage.uses_dma,
                                u64(std::bit_cast<u32>(ctx.sampler_lod_bias)), ForceAnisoWanted(),
                                Regs().ta_bc_base.Address<VAddr>());
    }
}

} // namespace Vulkan
