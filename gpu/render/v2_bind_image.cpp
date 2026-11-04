// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, runtime binder: one v2 stage's plan descriptors. The old path's
// BindTextures is the reference for every variant: the T# is rebuilt from the flattened user
// data and turned into a view by ImageViewInfo (2D/array/cube/depth), the S# gets the edits
// the shader made plus the gather-LZ clone, and constant tables are guest buffers.
#include "render/v2_bind_image.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <tuple>
#include <utility>

#include "render/pipeline.h"
#include "render/raster_internal.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "shader/v2/plan/plan.h"
#include "shader/v2/plan/sampler_edits.h"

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

void Rasterizer::BindV2Descriptors(const Pipeline& pipeline, const Shader::Info& stage, u32 stage_index,
                                   std::span<const ShaderV2::DescriptorBinding> descriptors,
                                   bool& uses_dma, u32& write_index) {
    // The v2 ABI: the stage reads its flattened user data (SGPRs and what the SRT walker copied
    // for them) from a storage buffer at its own binding. Copied per draw into the stream
    // buffer, like the old backend's Flatbuf resource.
    set_writes.resize(set_writes.size() + 1);
    const auto flat = stage.FlatUserData();
    // At least the SGPR word the module may index, zero-filled: a descriptor range of zero
    // bytes is not a valid storage buffer.
    std::array<u32, Shader::NUM_USER_DATA_REGS> padded{};
    const u32* data = flat.data();
    size_t words = flat.size();
    if (words < padded.size()) {
        std::ranges::copy(flat, padded.begin());
        data = padded.data();
        words = padded.size();
    }
    const u32 size = u32(words * sizeof(u32));
    auto& stream = buffer_cache.GetStreamBuffer();
    const u64 offset = stream.Copy(data, size, instance.StorageMinAlignment());
    buffer_infos.emplace_back(stream.Handle(), offset, size);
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
    // (spirv_memory.cpp BufferStride -> ConstantVar at ConstantTableBindingBase + root). Bind
    // that table range as the old SRT walker's flattened copy made the same word available.
    struct TableRange {
        u32 root;
        u32 bytes;
    };
    std::array<TableRange, Shader::NUM_USER_DATA_REGS> tables{};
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
        return;
    }
    // The module's own sampled images and samplers: rebuild each sharp from the stage's
    // flattened user data (the same record the SSBO carries) and bind it at its Plan slot.
    // image_infos/buffer_infos are static_vectors: their storage does not move, so a write's
    // pointer stays valid as later resources are appended (a reserve above the fixed capacity
    // would throw instead).
    set_writes.resize(set_writes.size() + descriptors.size() + table_count);
    for (u32 i = 0; i < table_count; ++i) {
        const u32 root = tables[i].root;
        const u32 bytes = (tables[i].bytes + 3u) & ~3u;
        VAddr address = 0;
        if (root + 1 < flat.size()) {
            address = (VAddr(flat[root]) | (VAddr(flat[root + 1]) << 32)) & 0xFFFFFFFFFFFFull;
        }
        const VideoCore::Buffer* buffer = nullptr;
        u64 table_offset = 0;
        if (address != 0) {
            std::tie(buffer, table_offset) =
                buffer_cache.ObtainBuffer(address, bytes, false);
        }
        const bool usable =
            buffer != nullptr && table_offset % instance.StorageMinAlignment() == 0;
        if (!usable) {
            static thread_local std::vector<u32> zeros;
            zeros.assign((bytes + 3) / 4, 0u);
            auto& zero_stream = buffer_cache.GetStreamBuffer();
            const u64 zero_offset =
                zero_stream.Copy(zeros.data(), bytes, instance.StorageMinAlignment());
            constant_table_infos.emplace_back(zero_stream.Handle(), zero_offset, bytes);
        } else {
            constant_table_infos.emplace_back(buffer->Handle(), table_offset, bytes);
            bound_buffers.emplace_back(buffer, table_offset, bytes, false, address);
            // The module reads the table on the GPU, unlike the old SRT walker's bind-time
            // copy: a buffer the GPU wrote needs the same barrier the read V# path asks for.
            needs_barrier |=
                runtime.IsBufferAccessed(buffer, table_offset, bytes, false) ||
                runtime.PagedReadNeedsBarrier(address, bytes);
        }
        set_writes[write_index++] = vk::WriteDescriptorSet{
            .dstBinding = ShaderV2::ConstantTableBindingBase + root,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .pBufferInfo = &constant_table_infos.back(),
        };
    }
    for (const auto& resource : descriptors) {
        if (resource.kind == ShaderV2::DescriptorKind::Constants) {
            // S_LOAD through a constant table: the pointer is the user-data SGPR pair at
            // `source[0]`, the module reads at the SMRD offsets from it (the plan traced them,
            // so the extent is known).
            const u32 root = resource.source[0];
            VAddr address = 0;
            if (root + 1 < flat.size()) {
                address = VAddr(flat[root]) | (VAddr(flat[root + 1]) << 32);
            }
            const u32 table_size = resource.immediate[0] + u32(resource.dwords) * sizeof(u32);
            const VideoCore::Buffer* buffer = nullptr;
            u64 table_offset = 0;
            if (address != 0) {
                std::tie(buffer, table_offset) =
                    buffer_cache.ObtainBuffer(address, table_size, false);
            }
            // An offset the device cannot express (storage alignment) would be a validation
            // error: bind zeros and say so once. A null table is what the old path reads as
            // zeros too.
            const bool usable =
                buffer != nullptr && table_offset % instance.StorageMinAlignment() == 0;
            if (!usable) {
                static std::atomic<u32> told{0};
                if (address != 0 && told.fetch_add(1) < 8) {
                    std::printf("V2 constants: table %#llx+%u unaligned (%llu)\n",
                                (unsigned long long)address, table_size,
                                (unsigned long long)table_offset);
                }
                static thread_local std::vector<u32> zeros;
                zeros.assign((table_size + 3) / 4, 0u);
                auto& zero_stream = buffer_cache.GetStreamBuffer();
                const u64 zero_offset =
                    zero_stream.Copy(zeros.data(), table_size, instance.StorageMinAlignment());
                buffer_infos.emplace_back(zero_stream.Handle(), zero_offset, table_size);
            } else {
                buffer_infos.emplace_back(buffer->Handle(), table_offset, table_size);
                bound_buffers.emplace_back(buffer, table_offset, table_size, false, address);
            }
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
            // The 64 KiB GDS window: append/consume index it from M0 without a V# base.
            BindV2GdsBuffer(resource, write_index);
            continue;
        }
        if (resource.kind == ShaderV2::DescriptorKind::StorageBuffer) {
            if (stage.hw_stage == Shader::HwStage::Compute) {
                // A dispatch's V# may be written; the compute slice tracks it like the old
                // compute path. The draw slice owns the read-only ring/BufferCache choice.
                BindV2ComputeBuffer(stage, flat, resource, write_index);
            } else {
                BindV2Buffer(pipeline, stage, flat, resource, write_index);
            }
            continue;
        }
        std::array<u32, 8> dwords{};
        // Table words (a V#/T#/S# in guest memory) are read through the user-data pointer as
        // the old SRT walker read them; the other words come from the flattened user data or
        // the immediate bits.
        const bool readable = V2BindTables::Resolve(resource, flat, dwords);
        const bool depth = (resource.usage & u32(GcnV2::Plan::UsageCompare)) != 0;
        if (resource.kind == ShaderV2::DescriptorKind::Sampler) {
            Gcn::Sampler sharp{};
            std::memcpy(&sharp, dwords.data(), sizeof(sharp));
            vk::Sampler sampler{};
            if (readable) {
                const auto choice = V2BindImage::PrepareSampler(
                    resource.usage, resource.sampler_edits, sharp, depth, sampler_lod_bias);
                sharp = choice.sharp;
                ForceAnisotropy(sharp, depth);
                sampler = texture_cache.GetSampler(sharp, Regs().ta_bc_base, depth,
                                                   choice.extra_lod_bias);
            }
            image_infos.emplace_back(sampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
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
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE,
                                     vk::ImageLayout::eShaderReadOnlyOptimal);
            set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = resource.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eSampledImage,
                .pImageInfo = &image_infos.back(),
            };
            continue;
        }
        Shader::ImageResource descriptor{};
        descriptor.is_depth = depth;
        descriptor.is_array = (resource.usage & u32(GcnV2::Plan::UsageArray)) != 0;
        // The native image, not a reduced scene proxy: the v2 module's view is the T# itself
        // and has no proxy-aware coordinate path.
        descriptor.needs_native = true;
        auto& entry = CachedImageDescEntry(sharp, descriptor);
        VideoCore::ImageId image_id = texture_cache.FindImage(entry.desc);
        // The same bookkeeping as BindTextures: an image sampled by this draw is marked bound,
        // so a color attachment of the same draw picks the feedback-loop layout and a reduced
        // pass leaves the image alone; a stencil image is read through its associated depth
        // image.
        if (const auto depth_image_id =
                texture_cache.GetAssociatedDepth(texture_cache.GetImage(image_id))) {
            image_id = depth_image_id;
        }
        auto& image = texture_cache.GetImage(image_id);
        if (image.binding.is_bound) {
            image.binding.force_general |= descriptor.is_written;
        }
        image.binding.is_bound = 1u;
        bound_images.emplace_back(image_id);
        auto& view = texture_cache.FindTexture(image_id, entry.desc, nullptr, true);
        needs_barrier |= TransitSampled(image, entry.desc, image.binding, false);
        image.usage.texture = 1u;
        image_infos.emplace_back(VK_NULL_HANDLE, *view.image_view, image.backing->state.layout);
        set_writes[write_index++] = vk::WriteDescriptorSet{
            .dstBinding = resource.binding,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eSampledImage,
            .pImageInfo = &image_infos.back(),
        };
    }
}

} // namespace Vulkan
