// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, compute slice. The gate and the module cache live here; the dispatch
// binder and the host comparison are Rasterizer members (rasterizer.h) so they can use the same
// buffer/texture caches and the same hazard tracking as the old compute path.
//
// Why a separate file: the draw slices (buffers, tables, image modifiers, render targets) change
// raster_bind.cpp and shader_v2.cpp in parallel; compute only needs one call site in each.

#include "render/v2_bind_compute.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "buffers/buffer.h"
#include "buffers/buffer_cache.h"
#include "common/alignment.h"
#include "common/hash.h"
#include "gcn/formats.h"
#include "gcn/regs_shader.h"
#include "gcn/sharps.h"
#include "render/pipeline_cache.h"
#include "render/raster_internal.h"
#include "render/shader_v2.h"
#include "shader/info.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/validate.h"
#include "shader/resource.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"
#include "vulkan/platform.h"
#include "vulkan/shader_module.h"

namespace Vulkan {
namespace {

constexpr u64 ComputeSalt = 0x43324D5055544531ull; ///< a v2 compute key never equals an old one

struct Stats {
    std::atomic<u64> seen{0};  ///< dispatches seen while the gate is on
    std::atomic<u64> bound{0}; ///< dispatches whose pipeline is a v2 compute one
    std::atomic<u32> rate_calls{0};
    std::chrono::steady_clock::time_point rate_time = std::chrono::steady_clock::now();
    std::mutex mutex;
    std::map<std::string, u64> reasons; ///< refused programs by reason, once each
    bool registered = false;
};

Stats& State() {
    static Stats stats;
    return stats;
}

void PrintSummaryLocked() {
    Stats& s = State();
    const u64 seen = s.seen.load(std::memory_order_relaxed);
    const u64 bound = s.bound.load(std::memory_order_relaxed);
    if (seen == 0) {
        return;
    }
    std::printf("V2 compute: %llu of %llu dispatches bound (%.1f%%)\n",
                static_cast<unsigned long long>(bound),
                static_cast<unsigned long long>(seen),
                seen != 0 ? 100.0 * double(bound) / double(seen) : 0.0);
    if (!s.reasons.empty()) {
        std::printf("V2 compute refusals:");
        for (const auto& [reason, count] : s.reasons) {
            std::printf(" %s %llu;", reason.c_str(), static_cast<unsigned long long>(count));
        }
        std::printf("\n");
    }
    std::fflush(stdout);
}

void PrintAtExit() {
    std::scoped_lock lock{State().mutex};
    PrintSummaryLocked();
}

void Bootstrap() {
    if (State().registered) {
        return;
    }
    State().registered = true;
    std::atexit(PrintAtExit);
}

void NoteReasonLocked(std::string reason) {
    ++State().reasons[std::move(reason)];
}

struct ModuleEntry {
    bool ok = false;
    std::string reason;
    std::string detail; ///< the translator's own message, for the next slice's log
    vk::ShaderModule module;
    std::vector<ShaderV2::DescriptorBinding> descriptors;
    u64 state = 0;
};

std::mutex& CacheMutex() {
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<u64, ModuleEntry>& Cache() {
    static std::unordered_map<u64, ModuleEntry> cache;
    return cache;
}

u32 FlatIndex(const GcnV2::Plan::DwordSource& source) {
    return source.root + source.offset / 4;
}

/// A program with a V# the old path reaches through the layer page table: the module binds a
/// sharp's base address directly, so such a dispatch stays on the old pipeline.
bool PagedBuffer(const Shader::Info& info) {
    if (!VideoCore::BufferCache::LayerPagedActive()) {
        return false;
    }
    for (const auto& buffer : info.buffers) {
        if (buffer.IsSpecial()) {
            continue; // GDS/LDS/flatbuf: bound by the binder itself, never paged
        }
        if (Shader::IsPagedBuffer(true, buffer.GetSharp(info), buffer.is_formatted,
                                  info.pgm_hash)) {
            return true;
        }
    }
    return false;
}

/// The V# formats the old path's specialization bakes in: a formatted buffer's access format is
/// read from the dispatch's V#, so a module is only valid for the formats it was translated with.
/// The module cache adds this to its key (the key otherwise has only the program and the compute
/// state, which do not change when a buffer is rebound with another format). A formatted buffer
/// whose V# the old frontend cannot read has no key-able format: refuse it, never reuse a module
/// translated with another one.
std::optional<u64> FormatSalt(const Shader::Info& info) {
    u64 salt = 0;
    for (const auto& buffer : info.buffers) {
        if (!buffer.is_formatted || buffer.IsSpecial()) {
            continue;
        }
        const auto format = GcnV2::Plan::FormatOfSharp(buffer.GetSharp(info));
        if (!format.valid) {
            return std::nullopt;
        }
        salt = HashCombine(salt, u64(u32(format.data_format)) |
                                     (u64(u32(format.num_format)) << 8) |
                                     (u64(u32(format.num_conversion)) << 16) |
                                     (u64(u32(format.swizzle.array[0])) << 24) |
                                     (u64(u32(format.swizzle.array[1])) << 32) |
                                     (u64(u32(format.swizzle.array[2])) << 40) |
                                     (u64(u32(format.swizzle.array[3])) << 48));
    }
    return salt;
}

/// A formatted buffer access needs the V# the old path reads for its specialization: the plan
/// knows which user-data dwords describe it, so read them from the flattened user data of this
/// dispatch (the binder later resolves the same dwords). Constants the plan folded are read as
/// immediates, like the binder does.
bool FetchBufferFormat(const Shader::Info& info, const GcnV2::Plan::Resource& resource,
                       Gcn::Buffer& sharp) {
    if (resource.dwords != 4 || resource.source_count != 4) {
        return false;
    }
    std::array<u32, 4> dwords{};
    const auto user_data = info.FlatUserData();
    for (u32 i = 0; i < 4; ++i) {
        const auto& source = resource.sources[i];
        if (source.table) {
            return false;
        }
        if (source.kind == GcnV2::Plan::RefKind::UserData) {
            const u32 flat = FlatIndex(source);
            if (flat >= user_data.size()) {
                return false;
            }
            dwords[i] = user_data[flat];
        } else if (source.kind == GcnV2::Plan::RefKind::Immediate) {
            dwords[i] = u32(source.value);
        } else {
            return false;
        }
    }
    std::memcpy(&sharp, dwords.data(), sizeof(dwords));
    return true;
}

/// The descriptor dwords of a resource come from the stage's flattened user data or from
/// immediates, never from a table or a runtime value: those stay on the old path.
bool BindableSources(const GcnV2::Plan::Resource& resource, u32 count, std::string& reason) {
    for (u32 i = 0; i < count; ++i) {
        const auto& source = resource.sources[i];
        if (source.table) {
            reason = "plan_table";
            return false;
        }
        if (source.kind == GcnV2::Plan::RefKind::Dynamic) {
            reason = "plan_dynamic";
            return false;
        }
        if (source.kind != GcnV2::Plan::RefKind::UserData &&
            source.kind != GcnV2::Plan::RefKind::Immediate) {
            reason = "plan_ref";
            return false;
        }
        if (source.modified != 0) {
            reason = "plan_modified";
            return false;
        }
    }
    return true;
}

/// The program-only part of the compute gate: the plan resources the compute binder rebuilds.
/// The old compute path binds LDS as a storage buffer and GDS from its own buffer; v2 declares
/// LDS as Workgroup storage (no descriptor) and GDS at a plan slot, so both are accepted here.
bool BindableComputePlan(const GcnV2::Plan::Plan& plan, const GcnV2::Spirv::ComputeInfo& info,
                         std::string& reason) {
    using Kind = GcnV2::Plan::ResourceKind;
    if (!plan.dynamic.empty()) {
        reason = "plan_dynamic";
        return false;
    }
    if (plan.shared_uses != 0 && info.lds_size == 0) {
        // A DS access without an allocated window cannot be given a Workgroup array.
        reason = "compute_lds";
        return false;
    }
    u32 buffers = 1; // the user-data record is a storage buffer too
    u32 images = 0;
    for (const auto& resource : plan.resources) {
        switch (resource.kind) {
        case Kind::Shared:
            break; // Workgroup storage, no descriptor
        case Kind::Gds:
            ++buffers;
            break;
        case Kind::Constant:
            if (resource.ref != GcnV2::Plan::RefKind::UserData || resource.source_count != 1 ||
                resource.sources[0].kind != GcnV2::Plan::RefKind::UserData) {
                reason = "plan_constant_ref";
                return false;
            }
            ++buffers;
            break;
        case Kind::Buffer:
            // A V# read from the user data, as the old compute path fetches it.
            if (resource.ref != GcnV2::Plan::RefKind::UserData || resource.dwords != 4 ||
                resource.source_count != 4) {
                reason = "plan_buffer_ref";
                return false;
            }
            if (!BindableSources(resource, 4, reason)) {
                return false;
            }
            ++buffers;
            break;
        case Kind::Image:
            if (resource.dwords != 8) {
                reason = "plan_dwords";
                return false;
            }
            if (!BindableSources(resource, 8, reason)) {
                return false;
            }
            if ((resource.usage & (GcnV2::Plan::UsageStore | GcnV2::Plan::UsageAtomic |
                                   GcnV2::Plan::UsageLoad)) != 0) {
                // Storage images are declared with a fixed RGBA32F view and a written image
                // needs the old path's format-correct view; not this slice.
                reason = "plan_storage_image";
                return false;
            }
            if (resource.image_mods != 0) {
                reason = "plan_image_mods";
                return false;
            }
            if ((resource.usage & GcnV2::Plan::UsageGatherLevelZero) != 0) {
                reason = "plan_gather_lz";
                return false;
            }
            ++images;
            break;
        case Kind::Sampler:
            if (resource.dwords != 4) {
                reason = "plan_dwords";
                return false;
            }
            if (!BindableSources(resource, 4, reason)) {
                return false;
            }
            ++images;
            break;
        }
    }
    if (buffers > Shader::NUM_BUFFERS) {
        reason = "plan_buffers";
        return false;
    }
    if (images > Shader::NUM_IMAGES) {
        reason = "plan_images";
        return false;
    }
    reason.clear();
    return true;
}

std::vector<ShaderV2::DescriptorBinding> BuildDescriptors(const GcnV2::Plan::Plan& plan) {
    using Kind = GcnV2::Plan::ResourceKind;
    std::vector<ShaderV2::DescriptorBinding> out;
    out.reserve(plan.resources.size());
    for (const auto& resource : plan.resources) {
        if (resource.kind == Kind::Shared) {
            continue; // Workgroup storage
        }
        ShaderV2::DescriptorBinding descriptor{};
        descriptor.binding = resource.slot;
        descriptor.dwords = u8(resource.dwords);
        descriptor.usage = u16(resource.usage);
        descriptor.sampler_edits = resource.sampler_edits;
        switch (resource.kind) {
        case Kind::Constant:
            descriptor.kind = ShaderV2::DescriptorKind::Constants;
            descriptor.source[0] = resource.root;
            descriptor.immediate[0] = resource.offset;
            break;
        case Kind::Buffer:
            descriptor.kind = ShaderV2::DescriptorKind::StorageBuffer;
            break;
        case Kind::Gds:
            descriptor.kind = ShaderV2::DescriptorKind::GdsBuffer;
            break;
        case Kind::Image:
            descriptor.kind = ShaderV2::DescriptorKind::SampledImage;
            break;
        case Kind::Sampler:
            descriptor.kind = ShaderV2::DescriptorKind::Sampler;
            break;
        case Kind::Shared:
            continue;
        }
        if (resource.kind == Kind::Buffer || resource.kind == Kind::Image ||
            resource.kind == Kind::Sampler) {
            for (u32 i = 0; i < resource.dwords && i < 8; ++i) {
                const auto& source = resource.sources[i];
                if (source.kind == GcnV2::Plan::RefKind::UserData) {
                    descriptor.source[i] = FlatIndex(source);
                } else {
                    descriptor.source[i] = ShaderV2::DescriptorBinding::FlatNone;
                    descriptor.immediate[i] = u32(source.value);
                }
            }
        }
        out.push_back(descriptor);
    }
    return out;
}

/// A refusal is counted once per (program, compute state), not once per dispatch.
void Attach(PipelineSelection& selection, ModuleEntry& entry, u64& compute_key) {
    constexpr u32 stage = u32(Shader::SwStage::Compute);
    if (!entry.ok) {
        return;
    }
    selection.modules[0] = entry.module;
    selection.v2_descriptors[stage] = &entry.descriptors;
    compute_key = HashCombine(compute_key, ComputeSalt ^ entry.state);
    State().bound.fetch_add(1, std::memory_order_relaxed);
}

void MaybePrintRates() {
    Stats& s = State();
    if ((s.rate_calls.fetch_add(1, std::memory_order_relaxed) & 63u) != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    std::scoped_lock lock{s.mutex};
    if (now - s.rate_time < std::chrono::seconds(10)) {
        return;
    }
    s.rate_time = now;
    PrintSummaryLocked();
}

} // namespace

namespace ShaderV2Compute {

void TryStage(PipelineSelection& selection, const Gcn::ComputeProgram& cs,
              std::span<const u32> code, const Instance& instance, u64& compute_key) {
    constexpr u32 stage = u32(Shader::SwStage::Compute);
    selection.v2_descriptors[stage] = nullptr;
    if (!ShaderV2::Enabled() || ShaderV2::OldSelectionForced() || code.empty()) {
        return;
    }
    const Shader::Info* info = selection.infos[0];
    if (info == nullptr) {
        return;
    }
    Bootstrap();
    State().seen.fetch_add(1, std::memory_order_relaxed);
    if (!ShaderV2::Allowed(info->pgm_hash)) {
        return;
    }

    GcnV2::Spirv::ComputeInfo compute{};
    compute.num_thread = {u32(cs.num_thread_x.full), u32(cs.num_thread_y.full),
                          u32(cs.num_thread_z.full)};
    compute.tgid_enable = {cs.IsTgidEnabled(0), cs.IsTgidEnabled(1), cs.IsTgidEnabled(2)};
    compute.user_data_dwords = cs.settings.num_user_regs;
    compute.lds_size = cs.SharedMemSize();
    u64 state = compute.user_data_dwords;
    for (u32 i = 0; i < 3; ++i) {
        state = HashCombine(state, u64(compute.num_thread[i]) |
                                       (u64(compute.tgid_enable[i]) << 32));
    }
    state = HashCombine(state, u64(compute.lds_size));
    const std::optional<u64> formats = FormatSalt(*info);
    if (formats) {
        state = HashCombine(state, *formats);
    }
    const u64 key = HashCombine(info->pgm_hash, state);
    {
        std::scoped_lock lock{CacheMutex()};
        const auto found = Cache().find(key);
        if (found != Cache().end()) {
            Attach(selection, found->second, compute_key);
            MaybePrintRates();
            return;
        }
    }

    ModuleEntry entry;
    entry.state = state;
    std::string reason;
    if (!formats) {
        // A formatted V# the old frontend cannot read cannot be part of the module key.
        reason = "format_unknown";
    } else if (instance.SubgroupSize() != 64) {
        // The module's lane masks, MBCNT and LDS layout assume GCN's 64-lane wave; the old
        // pipeline asks the driver for it explicitly (pipeline.cpp Wave64).
        reason = "wave_size";
    } else if (PagedBuffer(*info)) {
        // A V# this big (or crossing imports) goes through the page table in the old path: the
        // module would have to read that record, which the v2 ABI does not model. Per program,
        // not wholesale: most compute work buffers are small and bind directly.
        reason = "paged_buffer";
    } else if (compute.lds_size >
               instance.GetPhysicalDevice().getProperties().limits.maxComputeSharedMemorySize) {
        reason = "compute_lds";
    }
    GcnV2::Translation translation;
    if (reason.empty()) {
        const GcnV2::Plan::BufferFormatFetcher fetch =
            [info](const GcnV2::Plan::Resource& resource, Gcn::Buffer& sharp) {
                return FetchBufferFormat(*info, resource, sharp);
            };
        translation = GcnV2::Translate(code, GcnV2::Spirv::Stage::Compute, nullptr,
                                       instance.SubgroupSize(), &compute,
                                       ShaderV2::UserDataBindingFragment, &fetch, nullptr, nullptr);
        if (!translation.ok) {
            reason = translation.reason.empty() ? "translate" : translation.reason;
            entry.detail = translation.detail;
        }
    }
    if (reason.empty() && !BindableComputePlan(translation.plan, compute, reason)) {
        // reason set
    }
    if (reason.empty()) {
        std::string validation;
        if (!GcnV2::ValidateModule(translation.spirv, validation)) {
            std::printf("V2 compute: program %016llx: invalid module: %s\n",
                        static_cast<unsigned long long>(info->pgm_hash), validation.c_str());
            reason = "invalid";
        }
    }
    const vk::Device device = instance.GetDevice();
    if (reason.empty()) {
        entry.module = CompileSPV(translation.spirv, device);
        entry.descriptors = BuildDescriptors(translation.plan);
        entry.ok = true;
        SetObjectName(device, entry.module,
                      fmt::format("cs_{:016x}_v2", info->pgm_hash));
        std::printf("V2 compute: program %016llx %ux%ux%u translated (%zu words, %zu "
                    "descriptors)\n",
                    static_cast<unsigned long long>(info->pgm_hash), compute.num_thread[0],
                    compute.num_thread[1], compute.num_thread[2], translation.spirv.size(),
                    entry.descriptors.size());
    } else {
        entry.reason = reason;
        std::printf("V2 compute off: program %016llx %ux%ux%u: %s%s%s\n",
                    static_cast<unsigned long long>(info->pgm_hash), compute.num_thread[0],
                    compute.num_thread[1], compute.num_thread[2], reason.c_str(),
                    entry.detail.empty() ? "" : ": ", entry.detail.c_str());
    }
    {
        std::scoped_lock lock{CacheMutex()};
        if (!entry.ok) {
            NoteReasonLocked(entry.reason);
        }
        auto [it, inserted] = Cache().emplace(key, std::move(entry));
        Attach(selection, it->second, compute_key);
    }
    MaybePrintRates();
}

void PrintSummary() {
    if (!ShaderV2::Enabled()) {
        return;
    }
    std::scoped_lock lock{State().mutex};
    PrintSummaryLocked();
}

} // namespace ShaderV2Compute

void Rasterizer::BindV2GdsBuffer(const ShaderV2::DescriptorBinding& resource,
                                 u32& set_write_index) {
    // The whole 64 KiB window at byte offset 0: append/consume index it
    // from M0 without a V# base.
    const auto* gds = buffer_cache.GetGdsBuffer();
    buffer_infos.emplace_back(gds->Handle(), 0, gds->SizeBytes());
    needs_barrier |= runtime.IsBufferAccessed(gds, 0, gds->SizeBytes());
    bound_buffers.emplace_back(gds, 0, gds->SizeBytes(), true, 0);
    set_writes[set_write_index++] = vk::WriteDescriptorSet{
        .dstBinding = resource.binding,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eStorageBuffer,
        .pBufferInfo = &buffer_infos.back(),
    };
}

void Rasterizer::BindV2ComputeBuffer(const Shader::Info& stage, std::span<const u32> flat,
                                     const ShaderV2::DescriptorBinding& resource,
                                     u32& set_write_index) {
    // GCN in-buffer offsets from the sharp's base, so the descriptor has to
    // start at that base: the old path's push-data offset has no
    // counterpart in the v2 ABI (an unaligned offset is refused).
    std::array<u32, 8> sharp_dwords{};
    bool readable = true;
    for (u32 i = 0; i < resource.dwords; ++i) {
        if (resource.source[i] == ShaderV2::DescriptorBinding::FlatNone) {
            sharp_dwords[i] = resource.immediate[i];
        } else if (resource.source[i] < flat.size()) {
            sharp_dwords[i] = flat[resource.source[i]];
        } else {
            readable = false;
        }
    }
    Gcn::Buffer sharp{};
    std::memcpy(&sharp, sharp_dwords.data(), sizeof(sharp));
    const bool written =
        (resource.usage &
         u32(GcnV2::Plan::UsageWrite | GcnV2::Plan::UsageAtomic)) != 0;
    const VideoCore::Buffer* bound = nullptr;
    u64 bound_offset = 0;
    u64 bound_size = 0;
    const VAddr base = sharp.base_address;
    // The gate refused programs with a paged V#, but the sharp is
    // per dispatch: one that turns paged here would be read through a
    // page table the module does not know (zeros say so once).
    const bool paged = Shader::IsPagedBuffer(
        VideoCore::BufferCache::LayerPagedActive(), sharp, false,
        stage.pgm_hash);
    if (paged) {
        static std::atomic<u32> told{0};
        if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::printf("V2 buffer: %#llx+%u is paged at bind time\n",
                        (unsigned long long)base,
                        u32(sharp.GetSize()));
        }
    }
    if (readable && !paged && base != 0 && sharp.GetSize() != 0) {
        const u64 size = memory->ClampRangeSize(base, sharp.GetSize());
        std::tie(bound, bound_offset) =
            buffer_cache.ObtainBuffer(base, size, written, false);
        if (bound_offset % instance.StorageMinAlignment() == 0) {
            bound_size =
                std::min<u64>(size, bound->SizeBytes() - bound_offset);
        } else {
            static std::atomic<u32> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
                std::printf("V2 buffer: %#llx+%llu unaligned (%llu)\n",
                            (unsigned long long)base,
                            (unsigned long long)size,
                            (unsigned long long)bound_offset);
            }
            bound = nullptr;
        }
    }
    if (bound == nullptr) {
        // No sharp (or an unusable offset): a zero dword keeps the
        // descriptor valid; the old path binds what the sharp names.
        static constexpr u32 zero = 0;
        auto& stream = buffer_cache.GetStreamBuffer();
        const u64 zero_offset =
            stream.Copy(&zero, sizeof(zero), instance.StorageMinAlignment());
        buffer_infos.emplace_back(stream.Handle(), zero_offset, sizeof(zero));
    } else {
        buffer_infos.emplace_back(bound->Handle(), bound_offset, bound_size);
        bound_buffers.emplace_back(bound, bound_offset, u32(bound_size),
                                       written, base);
        if (written) {
            texture_cache.InvalidateMemoryFromGPU(base,
                                                  bound_size);
        }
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
