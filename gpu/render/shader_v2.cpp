// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_v2.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

#include "gcn/formats.h"
#include "common/hash.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"
#include "shader/frontend/fetch_shader.h"
#include "shader/info.h"
#include "shader/profile.h"
#include "shader/runtime_info.h"
#include "shader/v2/pipeline.h"
#include "shader/v2/slice.h"
#include "shader/v2/spirv/spirv.h"
#include "shader/v2/validate.h"

namespace Vulkan::ShaderV2 {

namespace {

constexpr u32 PrintEvery = 16;

struct AllowList {
    bool all = false;
    std::vector<u64> hashes;
};

AllowList ParseAllowList() {
    AllowList list;
    const char* text = bb_env("BB_SHADER_V2_ALLOW");
    if (text == nullptr) {
        return list;
    }
    const std::string_view input{text};
    std::string token;
    const auto flush = [&] {
        if (token.empty()) {
            return;
        }
        std::string lower;
        lower.reserve(token.size());
        for (const char c : token) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        if (lower == "all") {
            list.all = true;
        } else {
            if (lower.starts_with("0x")) {
                lower.erase(0, 2);
            }
            char* end = nullptr;
            const unsigned long long value = std::strtoull(lower.c_str(), &end, 16);
            if (end != lower.c_str() && *end == '\0') {
                list.hashes.push_back(value);
            }
        }
        token.clear();
    };
    for (const char c : input) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            token.push_back(c);
        } else {
            flush();
        }
    }
    flush();
    return list;
}

const AllowList& AllowedHashes() {
    static const AllowList list = ParseAllowList();
    return list;
}

struct Stats {
    std::atomic<u64> considered{0};
    std::atomic<u64> generated{0};
    std::atomic<u64> refused{0};
    std::atomic<u64> pairs_used{0};
    std::atomic<u64> pairs_refused{0};
    std::mutex mutex;
    std::map<std::string, u64> refused_reasons;
    std::map<std::string, u64> pair_reasons;
    std::set<u64> noted_generated;
    u64 last_print = 0;
    // Per-pair refusal accounting: a refused draw's program pair is the unit the next slice is
    // chosen from, and the aggregate reason counters alone do not say which pair carries them.
    struct PairDraws {
        u64 vs_hash = 0;
        u64 ps_hash = 0;
        u64 draws = 0;
        std::map<std::string, u64> reasons;
    };
    std::map<std::pair<u64, u64>, PairDraws> pair_draws;
    std::map<u64, std::string> module_refusals;
    std::atomic<u64> draws_bound{0};
    std::atomic<u64> draws_refused{0};
    std::atomic<u32> rate_calls{0}; ///< the cheap print gate: one clock read in 64 calls
    std::chrono::steady_clock::time_point rate_time = std::chrono::steady_clock::now();
    u64 rate_bound = 0; ///< the counters as of the last periodic print (deltas are comparable)
    u64 rate_refused = 0;
};

Stats& State() {
    static Stats stats;
    return stats;
}

void Note(bool ok, std::string_view reason) {
    Stats& s = State();
    if (ok) {
        s.generated.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    s.refused.fetch_add(1, std::memory_order_relaxed);
    std::scoped_lock lock{s.mutex};
    ++s.refused_reasons[std::string(reason)];
}

void PrintLocked(const char* when) {
    Stats& s = State();
    const u64 considered = s.considered.load(std::memory_order_relaxed);
    const u64 generated = s.generated.load(std::memory_order_relaxed);
    const u64 refused = s.refused.load(std::memory_order_relaxed);
    std::printf("V2 on (%s): %llu programs, %llu generated, %llu refused; pairs v2 %llu, "
                "pairs refused %llu\n",
                when, static_cast<unsigned long long>(considered),
                static_cast<unsigned long long>(generated),
                static_cast<unsigned long long>(refused),
                static_cast<unsigned long long>(s.pairs_used.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(s.pairs_refused.load(std::memory_order_relaxed)));
    if (!s.refused_reasons.empty()) {
        std::printf("V2 on refusals:");
        for (const auto& [reason, count] : s.refused_reasons) {
            std::printf(" %s %llu;", reason.c_str(), static_cast<unsigned long long>(count));
        }
        std::printf("\n");
    }
    if (!s.pair_reasons.empty()) {
        std::printf("V2 on pair refusals:");
        for (const auto& [reason, count] : s.pair_reasons) {
            std::printf(" %s %llu;", reason.c_str(), static_cast<unsigned long long>(count));
        }
        std::printf("\n");
    }
}

const char* DominantReason(const Stats::PairDraws& row) {
    const auto it = std::ranges::max_element(
        row.reasons, {}, [](const auto& entry) { return entry.second; });
    return it == row.reasons.end() ? "?" : it->first.c_str();
}

/// The top refused pairs, by draws: the exit summary is the only complete one (a stopped run
/// prints the same rows every 10 s from MaybePrintRates).
void PrintPairDrawsLocked() {
    Stats& s = State();
    if (s.pair_draws.empty()) {
        return;
    }
    std::vector<const Stats::PairDraws*> top;
    top.reserve(s.pair_draws.size());
    for (const auto& [key, row] : s.pair_draws) {
        (void)key;
        top.push_back(&row);
    }
    std::ranges::sort(top, std::greater{}, [](const Stats::PairDraws* row) { return row->draws; });
    std::printf("V2 refused pairs:");
    for (size_t i = 0; i < std::min<size_t>(12, top.size()); ++i) {
        const auto& row = *top[i];
        std::printf(" vs %016llx ps %016llx %s %llu;",
                    static_cast<unsigned long long>(row.vs_hash),
                    static_cast<unsigned long long>(row.ps_hash), DominantReason(row),
                    static_cast<unsigned long long>(row.draws));
    }
    std::printf("\n");
    // The same draws grouped by reason: the slice is picked by the reason, the pair says which
    // program it comes from.
    std::map<std::string, u64> reasons;
    for (const auto& [key, row] : s.pair_draws) {
        (void)key;
        for (const auto& [reason, draws] : row.reasons) {
            reasons[reason] += draws;
        }
    }
    std::vector<std::pair<std::string, u64>> by_reason(reasons.begin(), reasons.end());
    std::ranges::sort(by_reason, std::greater{}, &std::pair<std::string, u64>::second);
    std::printf("V2 refused reasons:");
    for (size_t i = 0; i < std::min<size_t>(8, by_reason.size()); ++i) {
        std::printf(" %s %llu;", by_reason[i].first.c_str(),
                    static_cast<unsigned long long>(by_reason[i].second));
    }
    std::printf("\n");
}

/// The draw-rate and top-refused-pair snapshot. Called from the per-draw selection, so the
/// clock read and the lock happen once in 64 calls: they would otherwise show up in the very
/// cost this experiment measures. (The coarse second counter is not the gate: the texture
/// collector stops ticking during a level load and the summary would be missing exactly there.)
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
    const u64 bound = s.draws_bound.load(std::memory_order_relaxed);
    const u64 refused = s.draws_refused.load(std::memory_order_relaxed);
    std::printf("V2 gated draws (10 s): bound %llu, refused %llu of %llu gated (cumulative "
                "%llu, %llu), frame %u\n",
                static_cast<unsigned long long>(bound - s.rate_bound),
                static_cast<unsigned long long>(refused - s.rate_refused),
                static_cast<unsigned long long>((bound - s.rate_bound) + (refused - s.rate_refused)),
                static_cast<unsigned long long>(bound), static_cast<unsigned long long>(refused),
                BbStats::frame_number.load(std::memory_order_relaxed));
    s.rate_bound = bound;
    s.rate_refused = refused;
    PrintPairDrawsLocked();
}

void PrintAtExit() {
    std::scoped_lock lock{State().mutex};
    PrintLocked("exit");
    PrintPairDrawsLocked();
}

void Bootstrap() {
    static const bool registered = [] {
        std::atexit(PrintAtExit);
        // Proves from the log that BB_SHADER_V2 reached this process, and which programs the
        // translator may take (the exit summary is lost when a test run is killed).
        const AllowList& list = AllowedHashes();
        std::printf("V2 on: allowlist %s (%zu hashes)\n", list.all ? "all" : "list",
                    list.hashes.size());
        return true;
    }();
    (void)registered;
}

bool BindablePlan(const GcnV2::Plan::Plan& plan, std::string& reason) {
    // The draw-time binder rebuilds a sharp from the flattened user data and binds a Vulkan
    // sampled image, sampler or storage buffer (a read V#: the module addresses it from the
    // sharp's base address). A written V# needs the old path's write tracking, a formatted V#
    // its draw-time format, a constant table a guest range, shared/GDS memory a backing buffer:
    // those stay on the old path until each has its own binder.
    if (!plan.dynamic.empty()) {
        reason = "plan_dynamic";
        return false;
    }
    if (plan.shared_uses != 0 || plan.gds_uses != 0) {
        reason = "plan_shared";
        return false;
    }
    for (const auto& resource : plan.resources) {
        using ResourceKind = GcnV2::Plan::ResourceKind;
        if (resource.kind == ResourceKind::Constant) {
            // S_LOAD through a pointer in the user data (a constant table): the binder turns
            // the pointer into a guest buffer and the module reads at the SMRD offset. Only a
            // plain user-data pointer is supported; an immediate address has no guest range.
            if (resource.ref != GcnV2::Plan::RefKind::UserData || resource.source_count != 1 ||
                resource.sources[0].kind != GcnV2::Plan::RefKind::UserData) {
                reason = "plan_constant_ref";
                return false;
            }
            continue;
        }
        if (resource.kind != ResourceKind::Image && resource.kind != ResourceKind::Sampler) {
            reason = "plan_buffer";
            return false;
        }
        if (resource.dwords != (resource.kind == ResourceKind::Image ? 8u : 4u)) {
            reason = "plan_dwords";
            return false;
        }
        for (u32 i = 0; i < resource.dwords; ++i) {
            const auto& source = resource.sources[i];
            if (source.table || source.kind == GcnV2::Plan::RefKind::Dynamic) {
                reason = "plan_table";
                return false;
            }
            if (source.kind != GcnV2::Plan::RefKind::UserData &&
                source.kind != GcnV2::Plan::RefKind::Immediate) {
                reason = "plan_ref";
                return false;
            }
            if (source.modified != 0) {
                // and/or rewrites of a descriptor dword are not applied by this binder.
                reason = "plan_modified";
                return false;
            }
        }
        if (resource.kind == ResourceKind::Image) {
            if ((resource.usage & (GcnV2::Plan::UsageStore | GcnV2::Plan::UsageAtomic)) != 0) {
                reason = "plan_storage_image";
                return false;
            }
            if (resource.image_mods != 0) {
                reason = "plan_image_mods";
                return false;
            }
        }
        if ((resource.usage & GcnV2::Plan::UsageGatherLevelZero) != 0) {
            reason = "plan_gather_lz";
            return false;
        }
    }
    reason.clear();
    return true;
}

u32 FlatIndex(const GcnV2::Plan::DwordSource& source) {
    // The tracer's root/offset address the flattened user data the same way the old path's
    // SharpFetch does: root is the SGPR of dword 0, offset is the byte distance to it.
    return source.root + source.offset / 4;
}

bool NeedsUnormFixup(const Shader::Profile& profile, const Shader::PsColorBuffer& color) {
    using ::Gcn::DataFormat;
    using ::Gcn::NumberFormat;
    const auto format = color.num_format;
    return profile.needs_unorm_fixup &&
           (format == NumberFormat::Unorm || format == NumberFormat::Snorm ||
            format == NumberFormat::Srgb) &&
           (color.data_format == DataFormat::Format8 || color.data_format == DataFormat::Format8_8 ||
            color.data_format == DataFormat::Format8_8_8_8);
}

} // namespace

u32 UserDataBinding(u32 sw_stage) {
    return sw_stage == u32(Shader::SwStage::Vertex) ? UserDataBindingVertex
                                                    : UserDataBindingFragment;
}

u64 StageHash(u64 pgm_hash, u32 sw_stage, u64 stage_state) {
    // The old cache's stage hash is HashCombine(pgm_hash, permutation); the high salt keeps a
    // v2 module from ever matching an old permutation by accident. `stage_state` covers what a
    // vertex module's draw state adds (the fetch attributes and the epilogue flags).
    return HashCombine(HashCombine(pgm_hash, 0x5632000000000000ull | u64(sw_stage)), stage_state);
}

bool BuildVertexStageInfo(const Shader::Info& info, const Shader::RuntimeInfo& runtime,
                          const Shader::Profile& profile, GcnV2::Spirv::VertexStageInfo& out,
                          std::string& reason) {
    if (info.hw_stage != Shader::HwStage::Vertex ||
        info.sw_stage != Shader::SwStage::Vertex || runtime.sw_stage != Shader::SwStage::Vertex) {
        reason = "vs_stage";
        return false;
    }
    const auto& vs = runtime.hw.vs;
    out.depth_negative_one_to_one = vs.emulate_depth_negative_one_to_one;
    out.clip_disabled = vs.clip_disable;
    out.max_viewport_width = profile.max_viewport_width;
    out.max_viewport_height = profile.max_viewport_height;
    out.num_input_vgprs = runtime.props.num_input_vgprs;
    if (out.num_input_vgprs > 3) {
        // The old prologue writes v0 and then v1..v3; a larger count would leave undefined
        // values the old module does write.
        reason = "vs_input_vgprs";
        return false;
    }
    out.step_rate_0 = runtime.sw.vs.step_rate_0;
    out.step_rate_1 = runtime.sw.vs.step_rate_1;
    // The user data SGPRs the driver uses for an indirect draw's base vertex/instance; the old
    // prologue replaces them with the Vulkan draw parameters (translate.cpp EmitPrologue).
    const auto user_data_reg = [&info](u16 sgpr_offset) -> s8 {
        static constexpr std::array StageUserDataBase{0u, 0x4cu, 0u, 0xccu, 0u, 0x14cu};
        if (sgpr_offset == 0) {
            return -1;
        }
        const u32 reg = sgpr_offset - StageUserDataBase[u32(info.hw_stage)];
        if (reg >= Shader::NUM_USER_DATA_REGS) {
            return -1;
        }
        return s8(reg);
    };
    const s8 base_vertex_sgpr = user_data_reg(runtime.sw.vs.vertex_sgpr_offset);
    const s8 base_instance_sgpr = user_data_reg(runtime.sw.vs.instance_sgpr_offset);
    const Shader::Gcn::FetchShaderData* fetch =
        info.has_fetch_shader ? Shader::Gcn::ParseFetchShaderRef(info) : nullptr;
    if (info.has_fetch_shader && fetch == nullptr) {
        reason = "fetch_parse";
        return false;
    }
    if (fetch != nullptr) {
        // The old prologue asserts when the fetch shader adds a base vertex/instance from a
        // different SGPR; such a draw has no equivalent prologue value, so it is refused.
        if (base_vertex_sgpr != -1 && fetch->vertex_offset_sgpr != -1 &&
            fetch->vertex_offset_sgpr != base_vertex_sgpr) {
            reason = "fetch_base_vertex";
            return false;
        }
        if (base_instance_sgpr != -1 && fetch->instance_offset_sgpr != -1 &&
            fetch->instance_offset_sgpr != base_instance_sgpr) {
            reason = "fetch_base_instance";
            return false;
        }
        for (const auto& attrib : fetch->attributes) {
            if (attrib.semantic >= 32) {
                // The old backend asserts this: the semantic is the Vulkan input location and a
                // vertex module cannot declare more than the guaranteed 32.
                reason = "vs_attr_location";
                return false;
            }
            const auto sharp = attrib.GetSharp(info);
            const auto conversion = sharp.GetNumberConversion();
            if (conversion == Gcn::NumberConversion::SrgbToNorm) {
                // The old backend decodes sRGB with a pow(); the v2 component conversion has no
                // such form, and an sRGB vertex attribute is not a V# number format the remap
                // produces. Refuse instead of binding a module with different values.
                reason = "vs_attr_srgb";
                return false;
            }
            for (const auto& existing : out.attributes) {
                if (existing.location == attrib.semantic &&
                    existing.number_format != sharp.GetNumberFmt()) {
                    reason = "vs_attr_type";
                    return false;
                }
            }
            out.attributes.push_back({
                .location = attrib.semantic,
                .dest_vgpr = attrib.dest_vgpr,
                .number_format = sharp.GetNumberFmt(),
                .number_conversion = conversion,
                .swizzle = sharp.DstSelect(),
            });
        }
    }
    out.subtract_base_vertex =
        base_vertex_sgpr != -1 && (fetch == nullptr || fetch->vertex_offset_sgpr == -1);
    out.subtract_base_instance =
        base_instance_sgpr != -1 && (fetch == nullptr || fetch->instance_offset_sgpr == -1);
    out.base_vertex_sgpr = base_vertex_sgpr != -1 ? u32(base_vertex_sgpr) : GcnV2::Spirv::VertexStageInfo::NoSgpr;
    out.base_instance_sgpr =
        base_instance_sgpr != -1 ? u32(base_instance_sgpr) : GcnV2::Spirv::VertexStageInfo::NoSgpr;
    reason.clear();
    return true;
}

u64 VertexStageHash(const GcnV2::Spirv::VertexStageInfo& info) {
    u64 hash = info.attributes.size();
    for (const auto& attribute : info.attributes) {
        hash = HashCombine(
            hash, u64(attribute.location) | (u64(attribute.dest_vgpr) << 8) |
                      (u64(u32(attribute.number_format)) << 16) |
                      (u64(u32(attribute.number_conversion)) << 24) |
                      (u64(u32(attribute.swizzle.array[0])) << 32) |
                      (u64(u32(attribute.swizzle.array[1])) << 40) |
                      (u64(u32(attribute.swizzle.array[2])) << 48) |
                      (u64(u32(attribute.swizzle.array[3])) << 56));
    }
    hash = HashCombine(hash, u64(info.num_input_vgprs) | (u64(info.step_rate_0) << 32));
    hash = HashCombine(hash, u64(info.step_rate_1) | (u64(info.depth_negative_one_to_one) << 32) |
                                 (u64(info.clip_disabled) << 33) |
                                 (u64(info.subtract_base_vertex) << 34) |
                                 (u64(info.subtract_base_instance) << 35));
    hash = HashCombine(hash, u64(info.base_vertex_sgpr));
    hash = HashCombine(hash, u64(info.base_instance_sgpr));
    hash = HashCombine(hash, u64(info.max_viewport_width) | (u64(info.max_viewport_height) << 32));
    return hash;
}

void NoteRefusal(std::string reason) {
    Note(false, reason);
}

namespace {
thread_local bool force_old_selection = false;
} // namespace

bool Enabled() {
    static const bool enabled = [] {
        const char* value = bb_env("BB_SHADER_V2");
        return value != nullptr &&
               (std::strcmp(value, "on") == 0 || std::strcmp(value, "verify") == 0);
    }();
    if (enabled) {
        Bootstrap();
    }
    return enabled;
}

bool Verify() {
    static const bool verify = [] {
        const char* value = bb_env("BB_SHADER_V2");
        return value != nullptr && std::strcmp(value, "verify") == 0;
    }();
    return verify && Enabled();
}

void ForceOldSelection(bool on) {
    force_old_selection = on;
}

bool OldSelectionForced() {
    return force_old_selection;
}

bool Allowed(u64 pgm_hash) {
    const AllowList& list = AllowedHashes();
    return list.all || std::ranges::find(list.hashes, pgm_hash) != list.hashes.end();
}

Generated Generate(const Shader::Info& info, std::span<const u32> code, u32 user_data_binding,
                   const GcnV2::Spirv::VertexStageInfo* vertex_info) {
    Generated result;
    result.user_data_binding = user_data_binding;
    if (!Enabled() || !Allowed(info.pgm_hash)) {
        result.reason = "not_allowed";
        return result;
    }
    State().considered.fetch_add(1, std::memory_order_relaxed);
    if (info.hw_stage != Shader::HwStage::Vertex && info.hw_stage != Shader::HwStage::Fragment) {
        result.reason = "stage";
        Note(false, result.reason);
        return result;
    }
    const bool vertex = info.hw_stage == Shader::HwStage::Vertex;
    const GcnV2::Spirv::Stage stage =
        vertex ? GcnV2::Spirv::Stage::Vertex : GcnV2::Spirv::Stage::Fragment;
    GcnV2::Translation translation =
        GcnV2::Translate(code, stage, nullptr, 0, nullptr, user_data_binding, nullptr, nullptr,
                         vertex ? vertex_info : nullptr, BindingBase);
    if (!translation.ok) {
        result.reason = translation.reason;
        Note(false, result.reason);
        return result;
    }
    if (!GcnV2::Slice::ProgramCompatible(translation.ir, translation.plan, stage, result.reason)) {
        Note(false, result.reason);
        return result;
    }
    if (!BindablePlan(translation.plan, result.reason)) {
        Note(false, result.reason);
        return result;
    }
    if (vertex && !translation.plan.resources.empty()) {
        // A mixed pair keeps the old fragment stage's bindings at slots 0..: a v2 vertex stage
        // with its own Plan slots would alias them, so the vertex stage binds resources only
        // when the whole pair is v2 (not in this slice).
        result.reason = "vs_resources";
        Note(false, result.reason);
        return result;
    }
    // The descriptor layout of the module, exactly as the SPIR-V generator decorated it: one
    // descriptor per Plan resource at binding = its stable slot.
    for (const auto& resource : translation.plan.resources) {
        using ResourceKind = GcnV2::Plan::ResourceKind;
        if (resource.kind == ResourceKind::Constant) {
            // S_LOAD through a table pointer in the user data: the module reads the guest range
            // at the SMRD offsets, so the binder needs the pointer's flat index and the extent
            // the traced accesses cover (offset of the first dword, then the loaded words).
            DescriptorBinding descriptor{};
            descriptor.binding = BindingBase + resource.slot;
            descriptor.kind = DescriptorKind::Constants;
            descriptor.dwords = u8(resource.dwords);
            descriptor.source[0] = resource.root;
            descriptor.immediate[0] = resource.offset;
            result.descriptors.push_back(descriptor);
            continue;
        }
        if (resource.kind != ResourceKind::Image && resource.kind != ResourceKind::Sampler) {
            continue; // refused by BindablePlan
        }
        DescriptorBinding descriptor{};
        descriptor.binding = BindingBase + resource.slot;
        descriptor.kind = resource.kind == ResourceKind::Image ? DescriptorKind::SampledImage
                                                               : DescriptorKind::Sampler;
        descriptor.dwords = u8(resource.dwords);
        descriptor.usage = u16(resource.usage);
        descriptor.sampler_edits = resource.sampler_edits;
        for (u32 i = 0; i < resource.dwords && i < 8; ++i) {
            const auto& source = resource.sources[i];
            if (source.kind == GcnV2::Plan::RefKind::UserData) {
                descriptor.source[i] = FlatIndex(source);
            } else {
                descriptor.source[i] = DescriptorBinding::FlatNone;
                descriptor.immediate[i] = u32(source.value);
            }
        }
        result.descriptors.push_back(descriptor);
    }
    std::string validation;
    if (!GcnV2::ValidateModule(translation.spirv, validation)) {
        result.reason = "invalid";
        std::printf("V2 on: program %016llx: invalid module: %s\n",
                    static_cast<unsigned long long>(info.pgm_hash), validation.c_str());
        Note(false, result.reason);
        return result;
    }
    result.spirv = std::move(translation.spirv);
    result.ok = true;
    Note(true, {});
    {
        // The allowlist is chosen from these lines: which programs the v2 gate accepts.
        std::scoped_lock lock{State().mutex};
        if (State().noted_generated.size() < 64 &&
            State().noted_generated.insert(HashCombine(info.pgm_hash, u64(info.hw_stage))).second) {
            std::printf("V2 on: program %016llx stage %u translated (%zu words, %zu descriptors)\n",
                        static_cast<unsigned long long>(info.pgm_hash),
                        static_cast<unsigned>(info.hw_stage), result.spirv.size(),
                        result.descriptors.size());
        }
    }
    const u64 considered = State().considered.load(std::memory_order_relaxed);
    if (considered % PrintEvery == 0) {
        std::scoped_lock lock{State().mutex};
        PrintLocked("progress");
    }
    return result;
}

bool PairCompatible(const Shader::Info& vs, const Shader::RuntimeInfo& vs_runtime,
                    const Shader::Info& fs, const Shader::RuntimeInfo& fs_runtime,
                    const Shader::Profile& profile, u32 v2_stages, std::string& reason) {
    if (vs.hw_stage != Shader::HwStage::Vertex || fs.hw_stage != Shader::HwStage::Fragment) {
        reason = "stage";
        return false;
    }
    // A mixed pair keeps the old module for the stage the translator refused; that module carries
    // its own vertex fetch, interpolation prologue and epilogues, so only the replaced stage's
    // runtime state constrains the pair.
    const bool v2_vs = (v2_stages & (1u << u32(Shader::SwStage::Vertex))) != 0;
    const bool v2_fs = (v2_stages & (1u << u32(Shader::SwStage::Fragment))) != 0;
    if (!v2_vs && !v2_fs) {
        reason = "no_v2_stage";
        return false;
    }
    const auto& v = vs_runtime.hw.vs;
    if (v2_vs) {
        // The v2 vertex module now emits the fetch inputs, the prologue's v0..v3 and the old
        // epilogue, so only what it still does not model keeps the pair on the old path.
        if (v.num_outputs != 0) {
            reason = "vs_system_outputs";
            return false;
        }
        if (v.user_clip_plane_mask != 0) {
            reason = "vs_clip_planes";
            return false;
        }
        if (v.motion_vectors) {
            reason = "vs_motion";
            return false;
        }
    }
    if (!v2_fs) {
        reason.clear();
        return true;
    }
    const auto& f = fs_runtime.hw.fs;
    if (f.motion_vectors) {
        reason = "fs_motion";
        return false;
    }
    if (f.clip_distance_emulation) {
        reason = "fs_clip";
        return false;
    }
    if (f.dual_source_blending) {
        reason = "fs_dual_source";
        return false;
    }
    // Fragment entry VGPRs are OpUndef in a v2 module: the old prologue is what writes the
    // SPI_PS_INPUT_ADDR allocations (FragCoord, front face, ancillary, sample coverage,
    // barycentrics) into V0... Any allocation shifts that layout, so a pair with one would read
    // a different value from the v2 module than from the old one (VINTRP reads are fine: they
    // go through InterpInputVar and are checked below). Perspective-at-center interpolation is
    // the module's own input form and stays; the other modes need decorations it does not emit.
    const auto& addr = f.addr_flags;
    if (addr.persp_sample_ena || addr.persp_centroid_ena || addr.persp_pull_model_ena ||
        addr.linear_sample_ena || addr.linear_center_ena || addr.linear_centroid_ena ||
        addr.line_stipple_tex_ena || addr.pos_x_float_ena || addr.pos_y_float_ena ||
        addr.pos_z_float_ena || addr.pos_w_float_ena || addr.front_face_ena ||
        addr.ancillary_ena || addr.sample_coverage_ena || addr.pos_fixed_pt_ena) {
        reason = "fs_vgpr_inputs";
        return false;
    }
    if ((f.mrtz_mask & 0xE) != 0) {
        reason = "fs_mrtz";
        return false;
    }
    if ((f.mrtz_mask & 1) != 0 && f.z_export_format != ::Gcn::ShaderExportFormat::ABGR_32) {
        reason = "fs_depth_format";
        return false;
    }
    for (u32 i = 0; i < std::min<u32>(f.num_inputs, 32); ++i) {
        const auto param = Shader::IR::Attribute(u32(Shader::IR::Attribute::Param0) + i);
        if (!fs.loads.GetAny(param)) {
            continue;
        }
        const auto& input = f.inputs[i];
        if (input.IsDefault()) {
            reason = "fs_input_default";
            return false;
        }
        if (input.is_flat) {
            reason = "fs_input_flat";
            return false;
        }
        if (input.param_index != i) {
            reason = "fs_input_location";
            return false;
        }
        const auto [primary, auxiliary] = fs.fs_interpolation[i];
        if (primary != Shader::Qualifier::Smooth || auxiliary != Shader::Qualifier::None) {
            reason = "fs_interp";
            return false;
        }
    }
    for (u32 cb = 0; cb < fs_runtime.hw.fs.color_buffers.size(); ++cb) {
        if ((fs.mrt_mask & (1u << cb)) == 0) {
            continue;
        }
        const auto& color = fs_runtime.hw.fs.color_buffers[cb];
        // The module writes 32-bit float components (compressed exports are unpacked as halves,
        // spirv_memory.cpp EmitExport): 32-bit layouts and ABGR_FP16 targets carry those values
        // unchanged. The other 16-bit targets need a format-specific unpack the module does not
        // emit, and Zero writes nothing.
        switch (color.export_format) {
        case ::Gcn::ShaderExportFormat::ABGR_32:
        case ::Gcn::ShaderExportFormat::R_32:
        case ::Gcn::ShaderExportFormat::GR_32:
        case ::Gcn::ShaderExportFormat::AR_32:
        case ::Gcn::ShaderExportFormat::ABGR_FP16:
            break;
        default:
            reason = "fs_color_format";
            return false;
        }
        if (color.num_conversion != ::Gcn::NumberConversion::None) {
            reason = "fs_color_convert";
            return false;
        }
        // The component order is draw state: the module selects each destination from the
        // pipeline key's swizzle (specialization constants 0..31, abi_v2/spec_constants.h).
        if (color.blend_self_scale) {
            reason = "fs_color_self_scale";
            return false;
        }
        if (::Gcn::GetNumberClass(color.num_format) != ::Gcn::NumberClass::Float) {
            reason = "fs_color_class";
            return false;
        }
        if (NeedsUnormFixup(profile, color)) {
            reason = "fs_color_unorm";
            return false;
        }
    }
    reason.clear();
    return true;
}

void NotePair(bool used, std::string reason) {
    if (!Enabled()) {
        return;
    }
    Stats& s = State();
    if (used) {
        s.pairs_used.fetch_add(1, std::memory_order_relaxed);
        s.draws_bound.fetch_add(1, std::memory_order_relaxed);
        MaybePrintRates();
        return;
    }
    s.pairs_refused.fetch_add(1, std::memory_order_relaxed);
    s.draws_refused.fetch_add(1, std::memory_order_relaxed);
    if (reason.empty()) {
        MaybePrintRates();
        return;
    }
    {
        std::scoped_lock lock{s.mutex};
        ++s.pair_reasons[reason];
    }
    // The exit summary is lost when the run is stopped: show each class once as it appears.
    static std::mutex seen_mutex;
    static std::set<std::string> seen;
    {
        std::scoped_lock lock{seen_mutex};
        if (seen.size() < 32 && seen.insert(reason).second) {
            std::printf("V2 off: pair: %s\n", reason.c_str());
        }
    }
    MaybePrintRates();
}

void NotePairDraw(u64 vs_hash, u64 ps_hash, std::string reason) {
    if (!Enabled()) {
        return;
    }
    Stats& s = State();
    {
        std::scoped_lock lock{s.mutex};
        Stats::PairDraws& row = s.pair_draws[{vs_hash, ps_hash}];
        row.vs_hash = vs_hash;
        row.ps_hash = ps_hash;
        ++row.draws;
        ++row.reasons[reason];
    }
    MaybePrintRates();
}

void NoteModuleRefusal(u64 stage_hash, std::string reason) {
    Stats& s = State();
    std::scoped_lock lock{s.mutex};
    if (s.module_refusals.size() < 4096) {
        s.module_refusals.emplace(stage_hash, std::move(reason));
    }
}

std::string ModuleRefusal(u64 stage_hash) {
    Stats& s = State();
    std::scoped_lock lock{s.mutex};
    const auto it = s.module_refusals.find(stage_hash);
    return it == s.module_refusals.end() ? std::string{} : it->second;
}

void PrintSummary() {
    if (!Enabled()) {
        return;
    }
    std::scoped_lock lock{State().mutex};
    PrintLocked("summary");
}

} // namespace Vulkan::ShaderV2
