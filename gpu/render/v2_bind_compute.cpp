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
#include <functional>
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
#include "games/game_profile.h"
#include "gcn/formats.h"
#include "gcn/regs_shader.h"
#include "gcn/sharps.h"
#include "render/pipeline_cache.h"
#include "render/raster_internal.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "shader/abi_v2/bindings.h"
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
};

Stats& State() {
    static Stats stats;
    return stats;
}

void PrintProgramsLocked(); // after the module cache: its per-program dispatch counts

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
    // Which programs the dispatches are: the hottest ones are what a correctness check can start
    // with, and a refused program's dispatches show how much of the frame the refusal costs. Also
    // the refusal classes, which are updated under the module cache's lock (not State's).
    PrintProgramsLocked();
    std::fflush(stdout);
}

void PrintAtExit() {
    std::scoped_lock lock{State().mutex};
    PrintSummaryLocked();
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
    u64 pgm = 0;        ///< the program, to sum its states in the exit summary
    u64 dispatches = 0; ///< dispatches this entry was selected for (its state)
};

std::mutex& CacheMutex() {
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<u64, ModuleEntry>& Cache() {
    static std::unordered_map<u64, ModuleEntry> cache;
    // The exit summary reads the cache and its lock: register it after both are constructed, so
    // it runs before their destructors. Registered here rather than at the first refusal, which
    // happens before the cache exists (an earlier handler would run after the destruction).
    static const bool summary = [] {
        std::atexit(PrintAtExit);
        return true;
    }();
    (void)summary;
    return cache;
}

void PrintProgramsLocked() {
    std::map<u64, u64> bound_by_program;
    std::map<std::string, u64> refused_dispatches;
    std::map<std::string, u64> refused_programs;
    std::map<std::pair<u64, std::string>, u64> refused_by_program;
    {
        std::scoped_lock cache_lock{CacheMutex()};
        refused_programs = State().reasons; // its writers hold this lock, not State's
        for (const auto& [key, entry] : Cache()) {
            if (entry.dispatches == 0) {
                continue;
            }
            if (entry.ok) {
                bound_by_program[entry.pgm] += entry.dispatches;
            } else {
                refused_dispatches[entry.reason] += entry.dispatches;
                refused_by_program[{entry.pgm, entry.reason}] += entry.dispatches;
            }
        }
    }
    if (!refused_programs.empty()) {
        std::printf("V2 compute refusals:");
        for (const auto& [reason, count] : refused_programs) {
            std::printf(" %s %llu;", reason.c_str(), static_cast<unsigned long long>(count));
        }
        std::printf("\n");
    }
    if (!refused_dispatches.empty()) {
        std::printf("V2 compute refusals (dispatches):");
        for (const auto& [reason, count] : refused_dispatches) {
            std::printf(" %s %llu;", reason.c_str(), static_cast<unsigned long long>(count));
        }
        std::printf("\n");
    }
    if (!bound_by_program.empty()) {
        std::vector<std::pair<u64, u64>> top{bound_by_program.begin(), bound_by_program.end()};
        std::ranges::sort(top, std::greater{}, &std::pair<u64, u64>::second);
        std::printf("V2 compute top programs:");
        for (size_t i = 0; i < std::min<size_t>(8, top.size()); ++i) {
            std::printf(" %016llx %llu;", static_cast<unsigned long long>(top[i].first),
                        static_cast<unsigned long long>(top[i].second));
        }
        std::printf("\n");
    }
    if (!refused_by_program.empty()) {
        // Which program carries each refusal class: the count above says how many dispatches
        // stay on the old path, this line says what to translate or bind next.
        std::vector<std::pair<std::pair<u64, std::string>, u64>> top{refused_by_program.begin(),
                                                                     refused_by_program.end()};
        std::ranges::sort(top, [](const auto& a, const auto& b) { return a.second > b.second; });
        std::printf("V2 compute top refused programs:");
        for (size_t i = 0; i < std::min<size_t>(8, top.size()); ++i) {
            std::printf(" %016llx %s %llu;",
                        static_cast<unsigned long long>(top[i].first.first),
                        top[i].first.second.c_str(),
                        static_cast<unsigned long long>(top[i].second));
        }
        std::printf("\n");
    }
}

u32 FlatIndex(const GcnV2::Plan::DwordSource& source) {
    return source.root + source.offset / 4;
}

/// Where one Plan descriptor's dwords come from, as the v2 binder reads them: flat user-data
/// indices, immediate bits, or a guest table pointer plus byte offset.
void SetDescriptorSources(const GcnV2::Plan::Resource& resource,
                          ShaderV2::DescriptorBinding& descriptor) {
    for (u32 i = 0; i < resource.dwords && i < 8; ++i) {
        const auto& source = resource.sources[i];
        if (source.table) {
            descriptor.source[i] = source.root;
            descriptor.table_offset[i] = source.offset;
            descriptor.table_mask |= u8(1u << i);
        } else if (source.kind == GcnV2::Plan::RefKind::UserData) {
            descriptor.source[i] = FlatIndex(source);
        } else {
            descriptor.source[i] = ShaderV2::DescriptorBinding::FlatNone;
            descriptor.immediate[i] = u32(source.value);
        }
    }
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
        // The binder below classifies the sharp with formatted=false; the module cannot read a
        // page table either way, so the gate must agree with it (a formatted crossing V# would
        // otherwise pass when BB_PAGED_FORMATTED=0 and be signed as a zero dword).
        if (Shader::IsPagedBuffer(true, buffer.GetSharp(info), false, info.pgm_hash)) {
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

/// The guest T# formats of the images this dispatch writes. The v2 storage image is declared
/// format-less (one module serves every compatible format), but its sampled type is F32: a
/// module built while the T# was float must not serve a later dispatch whose T# is integer, so
/// the module cache key carries the written images' formats (the old path's ImageType does).
u64 ImageFormatSalt(const Shader::Info& info) {
    u64 salt = 0;
    for (const auto& image : info.images) {
        if (!image.is_written) {
            continue;
        }
        const Gcn::Image sharp = image.GetSharp(info);
        salt = HashCombine(salt, u64(u32(sharp.GetDataFmt())) |
                                     (u64(u32(sharp.GetNumberFmt())) << 8));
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
    u32 table_root = ~0u;
    for (u32 i = 0; i < count; ++i) {
        const auto& source = resource.sources[i];
        if (source.modified != 0) {
            // A rewritten descriptor dword has no binder rule; a table word would also have to
            // be rewritten in the snapshot.
            reason = "plan_modified";
            return false;
        }
        if (source.table) {
            // A V#/T#/S# in a guest constant table: the binder reads the words through the
            // user-data pointer (V2BindTables::Resolve), as the old SRT walker read them. The
            // pointer itself must be a user-data SGPR pair: an immediate table address has no
            // guest range the binder can follow. Resolve reads every table word of the
            // descriptor through one pointer, so a descriptor assembled from two tables is not
            // bindable.
            if (source.kind != GcnV2::Plan::RefKind::UserData) {
                reason = "plan_table";
                return false;
            }
            if (table_root != ~0u && table_root != source.root) {
                reason = "plan_table";
                return false;
            }
            table_root = source.root;
            continue;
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
            // A store-only image is a format-less storage image and the binder binds the guest
            // T# view (CheckStorageImageFormats below refuses an integer-format one). Atomics
            // need a module format, and an image load still goes through the sampled binder with
            // a float type: both keep the old path.
            if ((resource.usage & (GcnV2::Plan::UsageAtomic | GcnV2::Plan::UsageLoad)) != 0 ||
                ((resource.usage & GcnV2::Plan::UsageStore) != 0 &&
                 (resource.usage & (GcnV2::Plan::UsageSample | GcnV2::Plan::UsageGather)) != 0)) {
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
            // The module adds PushData::buf_offsets[slot] (spirv_memory.cpp NodeBufferOffset);
            // compute is never the vertex stage, so its index is the plan slot.
            descriptor.offset_index = Shader::AbiV2::BufferOffsetIndex(false, resource.slot);
            break;
        case Kind::Gds:
            descriptor.kind = ShaderV2::DescriptorKind::GdsBuffer;
            break;
        case Kind::Image:
            // A store-only image (the gate refuses the other classes) is a format-less storage
            // image; the binder binds the guest T# view, whose format then decides the texels.
            descriptor.kind = (resource.usage & GcnV2::Plan::UsageStore) != 0
                                  ? ShaderV2::DescriptorKind::StorageImage
                                  : ShaderV2::DescriptorKind::SampledImage;
            break;
        case Kind::Sampler:
            descriptor.kind = ShaderV2::DescriptorKind::Sampler;
            break;
        case Kind::Shared:
            continue;
        }
        if (resource.kind == Kind::Buffer || resource.kind == Kind::Image ||
            resource.kind == Kind::Sampler) {
            SetDescriptorSources(resource, descriptor);
        }
        out.push_back(descriptor);
    }
    return out;
}

/// Where one Plan descriptor's dwords come from, as BuildDescriptors writes them: flat
/// user-data indices, immediate bits, or a guest table pointer plus byte offset.
ShaderV2::DescriptorBinding SourceBinding(const GcnV2::Plan::Resource& resource) {
    ShaderV2::DescriptorBinding binding{};
    binding.dwords = u8(resource.dwords);
    SetDescriptorSources(resource, binding);
    return binding;
}

/// The storage images the compute gate now accepts are declared format-less, but with the F32
/// sampled type: an integer guest T# would be written through the wrong type. The gate reads the
/// same T# words the binder will, so a per-dispatch format mismatch is refused, not corrupted.
bool CheckStorageImageFormats(const Shader::Info& info, const GcnV2::Plan::Plan& plan,
                              bool write_without_format, std::string& reason) {
    using Kind = GcnV2::Plan::ResourceKind;
    const auto user_data = info.FlatUserData();
    for (const auto& resource : plan.resources) {
        if (resource.kind != Kind::Image ||
            (resource.usage & GcnV2::Plan::UsageStore) == 0) {
            continue;
        }
        if (!write_without_format) {
            // The module declares the image format-less; without the device feature the module
            // or the pipeline would be invalid.
            reason = "plan_storage_image";
            return false;
        }
        std::array<u32, 8> dwords{};
        if (!V2BindTables::Resolve(SourceBinding(resource), user_data, dwords)) {
            reason = "plan_storage_image";
            return false;
        }
        Gcn::Image sharp{};
        std::memcpy(&sharp, dwords.data(), sizeof(sharp));
        if (sharp.GetDataFmt() == Gcn::DataFormat::FormatInvalid ||
            Gcn::IsBlockCoded(sharp.GetDataFmt())) {
            reason = "plan_storage_image_fmt";
            return false;
        }
        if (Gcn::IsInteger(sharp.GetNumberFmt())) {
            reason = "plan_storage_image_int";
            return false;
        }
    }
    reason.clear();
    return true;
}

/// A refusal is counted once per (program, compute state), not once per dispatch.
void Attach(PipelineSelection& selection, ModuleEntry& entry, u64& compute_key) {    constexpr u32 stage = u32(Shader::SwStage::Compute);
    ++entry.dispatches;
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
    if (!ShaderV2::Enabled() || !ShaderV2::ComputeEnabled() || ShaderV2::OldSelectionForced() ||
        (!bb_env_on("BB_SHADER_V2_COMPUTE") && !Game::ShaderV2Compute()) || code.empty()) {
        return;
    }
    const Shader::Info* info = selection.infos[0];
    if (info == nullptr) {
        return;
    }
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
    // The storage-image module is format-less but has the F32 sampled type; a dispatch whose
    // written T# is integer must not reuse a module built from a float one, and the cache hit
    // path never reaches CheckStorageImageFormats.
    state = HashCombine(state, ImageFormatSalt(*info));
    // Paging is per dispatch: the same program and formats can be dispatched once with a small
    // buffer and then with a buffer that only the page table reaches. The module cache key must
    // tell those apart, or the paged dispatch reuses the direct-binding module and its binder
    // below cannot bind the sharp (a zero dword until now).
    const bool paged = PagedBuffer(*info);
    if (paged) {
        static constexpr u64 kPagedSalt = 0x9e3779b97f4a7c15ull;
        state = HashCombine(state, kPagedSalt);
    }
    const u64 key = HashCombine(info->pgm_hash, state);
    bool cached = false;
    {
        std::scoped_lock lock{CacheMutex()};
        const auto found = Cache().find(key);
        if (found != Cache().end()) {
            Attach(selection, found->second, compute_key);
            cached = true;
        }
    }
    if (cached) {
        // Outside the module cache: the rate summary takes State's lock and then reads the cache
        // under CacheMutex (the PrintProgramsLocked order), and that must not be entered twice.
        MaybePrintRates();
        return;
    }

    ModuleEntry entry;
    entry.state = state;
    entry.pgm = info->pgm_hash;
    std::string reason;
    // BB_SHADER_V2=verify on inFAMOUS (2026-11-04): the v2 module of this program writes zeroes
    // where the old path writes the converted values (1x1x1 groups, 1 written buffer of 56 bytes,
    // 24 bytes differ, max float 1; the read V# of both binders resolved to the same storage).
    // Keep it on the old path until the translation is fixed.
    static constexpr u64 kVerifiedMismatch[] = {0xcfe61c5cull};
    const bool verified_mismatch = std::ranges::any_of(
        kVerifiedMismatch, [&](u64 hash) { return hash == info->pgm_hash; });
    if (verified_mismatch && !ShaderV2::Verify()) {
        reason = "verified_mismatch"; // verify mode still studies the program
    } else if (!formats) {
        // A formatted V# the old frontend cannot read cannot be part of the module key.
        reason = "format_unknown";
    } else if (instance.SubgroupSize() != 64) {
        // The module's lane masks, MBCNT and LDS layout assume GCN's 64-lane wave; the old
        // pipeline asks the driver for it explicitly (pipeline.cpp Wave64).
        reason = "wave_size";
    } else if (paged) {
        // A V# this big (or crossing imports) goes through the page table in the old path: the
        // module would have to read that record, which the v2 ABI does not model. Per dispatch,
        // not per program: most compute work buffers are small and bind directly, and the same
        // program is dispatched with both.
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
        CheckStorageImageFormats(*info, translation.plan,
                                 instance.IsStorageImageWriteWithoutFormatEnabled(), reason);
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
    // BB_SHADER_V2_SPIRV_DUMP=<dir>: the compute binder makes its module itself, so the draw
    // path's dump in pipeline_compile.cpp does not see it; write the same name here.
    static const char* spirv_dump_dir = bb_env("BB_SHADER_V2_SPIRV_DUMP");
    if (reason.empty() && spirv_dump_dir != nullptr && !translation.spirv.empty()) {
        const std::string path =
            fmt::format("{}/v2_{:016x}_{}.spv", spirv_dump_dir,
                        u64(info->pgm_hash), u32(Shader::SwStage::Compute));
        if (FILE* file = std::fopen(path.c_str(), "wb")) {
            std::fwrite(translation.spirv.data(), sizeof(u32), translation.spirv.size(), file);
            std::fclose(file);
        }
    }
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
                                 u32& set_write_index, DrawBindingContext& ctx) {
    auto& set_writes = ctx.set_writes;
    auto& buffer_infos = ctx.buffer_infos;
    // The whole 64 KiB window at byte offset 0: append/consume index it
    // from M0 without a V# base.
    const auto* gds = buffer_cache.GetGdsBuffer();
    buffer_infos.emplace_back(gds->Handle(), 0, gds->SizeBytes());
    ctx.needs_barrier |= runtime.IsBufferAccessed(gds, 0, gds->SizeBytes());
    ctx.bound_buffers.emplace_back(gds, 0, gds->SizeBytes(), true, 0);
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
                                     u32& set_write_index, DrawBindingContext& ctx) {
    auto& set_writes = ctx.set_writes;
    auto& buffer_infos = ctx.buffer_infos;
    // GCN in-buffer offsets are relative to the sharp's base. A Vulkan descriptor must start at
    // StorageMinAlignment, so an unaligned cache offset is bound aligned down and the remainder
    // goes through PushData::buf_offsets, exactly as the old BindGuestBuffer and the v2 draw
    // binder (v2_bind_buffer.cpp) do; the module adds it back (spirv_memory.cpp
    // NodeBufferOffset).
    std::array<u32, 8> sharp_dwords{};
    bool readable = true;
    if (resource.table_mask != 0) {
        // A V# in a guest constant table: read the dwords through the user-data pointer, the
        // way the old path's SRT walker read them (the draw binder resolves the same words).
        readable = V2BindTables::Resolve(resource, flat, sharp_dwords);
    } else {
        for (u32 i = 0; i < resource.dwords; ++i) {
            if (resource.source[i] == ShaderV2::DescriptorBinding::FlatNone) {
                sharp_dwords[i] = resource.immediate[i];
            } else if (resource.source[i] < flat.size()) {
                sharp_dwords[i] = flat[resource.source[i]];
            } else {
                readable = false;
            }
        }
    }
    Gcn::Buffer sharp{};
    std::memcpy(&sharp, sharp_dwords.data(), sizeof(sharp));
    const bool written =
        (resource.usage &
         u32(GcnV2::Plan::UsageWrite | GcnV2::Plan::UsageAtomic)) != 0;
    // BB_COPY_SKIP_SAME: the old BindBuffers binds the filtered control list in place of the
    // game's buffer 0. The module addresses entries from the descriptor's base, so the same
    // override keeps the two passes on the same list (the V# words it reads for the stride and
    // the record count still describe the same 12-byte entries). Compare the sharp, not the
    // slot: only that buffer is the control list.
    const Gcn::Buffer control_sharp =
        !stage.buffers.empty() && !stage.buffers[0].IsSpecial()
            ? stage.buffers[0].GetSharp(stage)
            : Gcn::Buffer::Null();
    if (copy_control.buffer != nullptr &&
        std::memcmp(&sharp, &control_sharp, sizeof(sharp)) == 0) {
        ctx.push_data.AddOffset(resource.offset_index, 0);
        buffer_infos.emplace_back(copy_control.buffer->Handle(), copy_control.offset,
                                  copy_control.size);
        set_writes[set_write_index++] = vk::WriteDescriptorSet{
            .dstBinding = resource.binding,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .pBufferInfo = &buffer_infos.back(),
        };
        return;
    }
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
    u64 bound_adjust = 0;
    u64 guest_offset = 0;
    u64 guest_size = 0;
    if (readable && !paged && base != 0 && sharp.GetSize() != 0) {
        guest_size = memory->ClampRangeSize(base, sharp.GetSize());
        std::tie(bound, bound_offset) =
            buffer_cache.ObtainBuffer(base, guest_size, written, false);
        guest_offset = bound_offset;
        const u64 alignment = instance.StorageMinAlignment();
        const u64 offset_aligned = Common::AlignDown(bound_offset, alignment);
        bound_adjust = bound_offset - offset_aligned;
        if (bound == nullptr || bound_adjust >= 256) {
            // PushData::buf_offsets holds one byte per slot; a descriptor further below its
            // range cannot be expressed.
            bound = nullptr;
        } else {
            // The module reads this slot's byte from the same stage split index the draw binder
            // uses (Shader::AbiV2::BufferOffsetIndex; compute counts from 0 like the PS).
            if (bound_adjust != 0) {
                static std::atomic<u32> told{0};
                if (told.fetch_add(1, std::memory_order_relaxed) < 8) {
                    std::printf("V2 buffer: %#llx+%llu bound %llu below (adjust %llu)\n",
                                (unsigned long long)base,
                                (unsigned long long)guest_size,
                                (unsigned long long)offset_aligned,
                                (unsigned long long)bound_adjust);
                }
            }
            ctx.push_data.AddOffset(resource.offset_index, u32(bound_adjust));
            bound_offset = offset_aligned;
            bound_size =
                std::min<u64>(guest_size + bound_adjust, bound->SizeBytes() - bound_offset);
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
        // The guest range, not the aligned descriptor: the old BindGuestBuffer records the same
        // pair, and the access trace is what orders the previous GPU writes before this
        // dispatch (the v2 draw binder does this too).
        ctx.bound_buffers.emplace_back(bound, guest_offset, u32(guest_size), written, base);
        ctx.needs_barrier |= runtime.IsBufferAccessed(bound, guest_offset, guest_size, written);
        if (written) {
            texture_cache.InvalidateMemoryFromGPU(base, guest_size);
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
