// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_v2.h"

#include <algorithm>
#include <array>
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
#include <tuple>
#include <utility>
#include <vector>

#include "gcn/formats.h"
#include "gcn/regs_raster.h"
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

struct HashList {
    bool all = false;
    bool none = false; ///< an explicit "none": the list is empty by request
    std::vector<u64> hashes;
};

HashList ParseHashList(const char* name) {
    HashList list;
    const char* text = bb_env(name);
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
        } else if (lower == "none") {
            list.none = true;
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

const HashList& AllowedHashes() {
    static const HashList list = ParseHashList("BB_SHADER_V2_ALLOW");
    return list;
}

/// Bloodborne programs whose v2 modules corrupt the frame. The fragment programs of the
/// 2026-11-04 bisection (1616-1794 draws of the Hunter's Dream) are fixed by the merged
/// VM-export discard and EXEC-masked writeback: with every one of the scene's 48 fragment
/// programs on v2 the frame matches the old path. The copy compute program (fefebf9f) needed
/// BB_SHADER_V2_COMPUTE=1 to corrupt it; its paged bindings now refuse it per dispatch (the
/// module cache key includes the paged state, v2_bind_compute.cpp), so nothing is denied here.
/// An explicit BB_SHADER_V2_DENY list still lets one program be held back for a bisection.
constexpr std::array<u64, 0> BuiltinDenyHashes = {};

const HashList& DeniedHashes() {
    static const HashList list = [] {
        HashList parsed = ParseHashList("BB_SHADER_V2_DENY");
        if (parsed.none) {
            return HashList{};
        }
        if (bb_env("BB_SHADER_V2_DENY") != nullptr) {
            // An explicit list replaces the built-in one: retesting a single program must not
            // keep the other built-in hashes denied.
            return parsed;
        }
        HashList builtin;
        builtin.hashes.assign(BuiltinDenyHashes.begin(), BuiltinDenyHashes.end());
        return builtin;
    }();
    return list;
}

bool Denied(u64 pgm_hash) {
    const HashList& list = DeniedHashes();
    return std::ranges::find(list.hashes, pgm_hash) != list.hashes.end();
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
        const HashList& allow = AllowedHashes();
        const HashList& deny = DeniedHashes();
        std::printf("V2 on: allowlist %s (%zu hashes), denylist %zu hashes\n",
                    allow.all ? "all" : "list", allow.hashes.size(), deny.hashes.size());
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
    // Table descriptors bind like the other ones: the binder reads the same guest words the old
    // SRT walker copied into the flattened user data (v2_bind_image.cpp).
    // On by default: the heavy-scene frame is clean with the read V# binder, which follows the
    // old path's ring/ObtainBuffer choice; BB_SHADER_V2_BUFFER=0 keeps buffers on the old path.
    static const bool buffer_binder = !bb_env_off("BB_SHADER_V2_BUFFER");
    // The image-modifier binder and the table binder were verified apart: a sampled image
    // whose descriptor words come from a guest table reaches the modifier path only when both
    // slices are on, and that combination has no verify evidence yet (the title-screen pair
    // 0b0acf50/cbbca5dc diverges by 169/255 there). Keep it refused until a run proves it.
    bool uses_table_word = false;
    bool has_image_mods = false;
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
        if (resource.kind != ResourceKind::Image && resource.kind != ResourceKind::Sampler &&
            !(resource.kind == ResourceKind::Buffer && buffer_binder)) {
            reason = "plan_buffer";
            return false;
        }
        if (resource.dwords != (resource.kind == ResourceKind::Image ? 8u : 4u)) {
            reason = "plan_dwords";
            return false;
        }
        for (u32 i = 0; i < resource.dwords; ++i) {
            const auto& source = resource.sources[i];
            if (source.kind == GcnV2::Plan::RefKind::Dynamic) {
                reason = "plan_ref";
                return false;
            }
            if (source.kind != GcnV2::Plan::RefKind::UserData &&
                source.kind != GcnV2::Plan::RefKind::Immediate) {
                reason = "plan_ref";
                return false;
            }
            if (source.modified != 0) {
                // The tracer recognizes the game's S# dword 0 rewrites as pure sampler edits
                // (SamplerEdit*), and the binder replays them on the raw S#. Any other and/or
                // rewrite of a descriptor dword has no binder rule.
                if (resource.kind == ResourceKind::Sampler &&
                    source.modified == source.benign_ops) {
                    continue;
                }
                reason = "plan_modified";
                return false;
            }
            uses_table_word |= source.table;
            if (source.table && source.kind != GcnV2::Plan::RefKind::UserData) {
                // A table dword is read through the pointer in the user data; an immediate
                // table address has no guest range the binder can follow.
                reason = "plan_table";
                return false;
            }
        }
        if (resource.kind == ResourceKind::Image &&
            (resource.usage & (GcnV2::Plan::UsageStore | GcnV2::Plan::UsageAtomic)) != 0) {
            reason = "plan_storage_image";
            return false;
        }
        has_image_mods |= resource.kind == ResourceKind::Image && resource.image_mods != 0;
        if (resource.kind == ResourceKind::Buffer && resource.slot >= Shader::NUM_BUFFERS) {
            // The binder reports the bytes below the storage alignment in
            // Shader::PushData::buf_offsets, one byte per plan slot below NUM_BUFFERS.
            reason = "plan_buffer_offset";
            return false;
        }
        if (resource.kind == ResourceKind::Buffer &&
            (resource.usage & (GcnV2::Plan::UsageStore | GcnV2::Plan::UsageAtomic |
                               GcnV2::Plan::UsageWrite)) != 0) {
            // A V# the shader writes needs the old path's write tracking and barrier bookkeeping;
            // the v2 binder only reads guest ranges yet.
            reason = "plan_buffer_store";
            return false;
        }
        if (resource.kind == ResourceKind::Sampler &&
            (resource.sampler_edits & GcnV2::Plan::SamplerEditAnisoOffAtLod0) != 0) {
            // The old path applies this mask only when the T# names a single mip
            // (DisableAnisoIfSingleLod reads T# dword 3); the S# alone cannot tell, and the
            // binder has no T# at bind time.
            reason = "plan_sampler_tlod";
            return false;
        }
        // The sampling modifiers (LOD, bias, derivatives, offsets, compare, LZ) select the
        // value the module computes, not the descriptor; the one binding variant they need is
        // the gather-LZ sampler clone (render/v2_bind_image.cpp). The modifiers the translator
        // cannot lower (coarse derivatives, LOD clamp) fail the module before the plan.
    }
    if (uses_table_word && has_image_mods) {
        reason = "plan_table_image_mods";
        return false;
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
                          const Shader::Profile& profile,
                          const Gcn::VsOutputControl& output_control,
                          GcnV2::Spirv::VertexStageInfo& out, std::string& reason) {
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
    // POS1..3 carry draw state, not program state: the same EXP target means the point size, a
    // layer or a distance depending on PA_CL_VS_OUT_CNTL. Passing the draw's map lets the
    // module export those components instead of being refused (export_target).
    out.exports = GcnV2::Spirv::VertexExportMapFromControl(output_control);
    if (profile.needs_clip_distance_emulation) {
        // A host without clip distances cannot take the built-in this module would write; the
        // old path lowers the distances to fragment inputs instead (pipeline_key
        // NeedsClipDistanceEmulation). Refusing here keeps such a module from being created at
        // all, rather than only from being paired.
        for (const auto& position : out.exports.position) {
            for (const auto& slot : position) {
                if (slot.output == GcnV2::Spirv::ExportOutput::ClipDistance) {
                    reason = "vs_clip_emulation";
                    return false;
                }
            }
        }
    }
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
    for (const auto& vector : info.exports.position) {
        for (const auto& slot : vector) {
            hash = HashCombine(hash, u64(u32(slot.output)) | (u64(slot.index) << 8));
        }
    }
    return hash;
}

bool BuildFragmentStageInfo(const Shader::Info& info, const Shader::RuntimeInfo& runtime,
                            const Shader::Profile& profile,
                            GcnV2::Spirv::FragmentStageInfo& out, std::string& reason) {
    if (info.hw_stage != Shader::HwStage::Fragment) {
        reason = "fs_stage";
        return false;
    }
    if (profile.needs_manual_interpolation) {
        // The old fragment module interpolates from the per-vertex attributes by hand (the host
        // has fragment-shader barycentrics but no AMD barycentrics); the v2 module asks the host
        // for the AMD builtins, so the pair would read different values.
        reason = "fs_manual_interp";
        return false;
    }
    const auto& fs = runtime.hw.fs;
    if (fs.addr_flags.pos_fixed_pt_ena) {
        // The old prologue writes nothing for the fixed-point position slot either: a program
        // that reads it reads an uninitialized VGPR. Keep such pairs on the old path rather than
        // guess a value the old module does not compute.
        reason = "fs_pos_fixed";
        return false;
    }
    const auto& addr = fs.addr_flags;
    out.persp_sample = addr.persp_sample_ena != 0;
    out.persp_center = addr.persp_center_ena != 0;
    out.persp_centroid = addr.persp_centroid_ena != 0;
    out.persp_pull_model = addr.persp_pull_model_ena != 0;
    out.linear_sample = addr.linear_sample_ena != 0;
    out.linear_center = addr.linear_center_ena != 0;
    out.linear_centroid = addr.linear_centroid_ena != 0;
    out.line_stipple = addr.line_stipple_tex_ena != 0;
    out.pos_x = addr.pos_x_float_ena != 0;
    out.pos_y = addr.pos_y_float_ena != 0;
    out.pos_z = addr.pos_z_float_ena != 0;
    out.pos_w = addr.pos_w_float_ena != 0;
    out.front_face = addr.front_face_ena != 0;
    out.ancillary = addr.ancillary_ena != 0;
    out.sample_coverage = addr.sample_coverage_ena != 0;
    const auto& en = fs.en_flags;
    out.en_pos_x = en.pos_x_float_ena != 0;
    out.en_pos_y = en.pos_y_float_ena != 0;
    out.en_pos_z = en.pos_z_float_ena != 0;
    out.en_pos_w = en.pos_w_float_ena != 0;
    out.en_front_face = en.front_face_ena != 0;
    out.en_ancillary = en.ancillary_ena != 0;
    out.en_sample_coverage = en.sample_coverage_ena != 0;
    out.front_face_all_bits = fs.front_face_all_bits;
    out.num_samples = fs.num_samples;
    out.num_inputs = fs.num_inputs;
    for (u32 i = 0; i < out.inputs.size(); ++i) {
        const auto& input = fs.inputs[i];
        // The location the old module declares the interpolant at is SPI_PS_INPUT_CNTL's
        // OFFSET, not the slot number (backend/spirv/spirv_emit_context.cpp).
        out.inputs[i].location = input.param_index;
        out.inputs[i].default_value = input.default_value;
        out.inputs[i].is_default = input.IsDefault();
        out.inputs[i].is_flat = input.is_flat;
    }
    out.supports_amd = profile.supports_amd_shader_explicit_vertex_parameter;
    reason.clear();
    return true;
}

u64 FragmentStageHash(const GcnV2::Spirv::FragmentStageInfo& info) {
    const auto combine = [](u64 hash, bool value) { return HashCombine(hash, u64(value)); };
    u64 hash = 0;
    hash = combine(hash, info.persp_sample);
    hash = combine(hash, info.persp_center);
    hash = combine(hash, info.persp_centroid);
    hash = combine(hash, info.persp_pull_model);
    hash = combine(hash, info.linear_sample);
    hash = combine(hash, info.linear_center);
    hash = combine(hash, info.linear_centroid);
    hash = combine(hash, info.line_stipple);
    hash = combine(hash, info.pos_x);
    hash = combine(hash, info.pos_y);
    hash = combine(hash, info.pos_z);
    hash = combine(hash, info.pos_w);
    hash = combine(hash, info.front_face);
    hash = combine(hash, info.ancillary);
    hash = combine(hash, info.sample_coverage);
    hash = combine(hash, info.en_pos_x);
    hash = combine(hash, info.en_pos_y);
    hash = combine(hash, info.en_pos_z);
    hash = combine(hash, info.en_pos_w);
    hash = combine(hash, info.en_front_face);
    hash = combine(hash, info.en_ancillary);
    hash = combine(hash, info.en_sample_coverage);
    hash = combine(hash, info.front_face_all_bits);
    hash = combine(hash, info.supports_amd);
    hash = HashCombine(hash, u64(info.num_samples) | (u64(info.num_inputs) << 32));
    for (const auto& input : info.inputs) {
        hash = HashCombine(hash, u64(input.location) | (u64(input.default_value) << 8) |
                                     (u64(input.is_default) << 16) |
                                     (u64(input.is_flat) << 17));
    }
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

bool Verify2() {
    static const bool verify2 = [] {
        const char* value = bb_env("BB_SHADER_V2");
        return value != nullptr && std::strcmp(value, "verify2") == 0;
    }();
    return verify2 && Enabled();
}

void ForceOldSelection(bool on) {
    force_old_selection = on;
}

bool OldSelectionForced() {
    return force_old_selection;
}

bool Allowed(u64 pgm_hash) {
    const HashList& list = AllowedHashes();
    return !Denied(pgm_hash) &&
           (list.all || std::ranges::find(list.hashes, pgm_hash) != list.hashes.end());
}

bool ComputeEnabled() {
    static const bool enabled = [] {
        // =verify compares a direct dispatch's written buffers with the old compute pipeline, and
        // =verify2 does the same into the real targets, so both need the compute modules on v2.
        // Indirect and copy dispatches are recorded without that comparison. =on takes the
        // explicit opt-in and leaves an ordinary dispatch unverified. The heavy-scene frame is
        // clean with the remainder on the old path, so =on routes compute by default;
        // BB_SHADER_V2_COMPUTE=0 keeps a dispatch on the old pipeline.
        const char* value = bb_env("BB_SHADER_V2");
        if (value == nullptr) {
            return false;
        }
        return std::strcmp(value, "verify") == 0 || std::strcmp(value, "verify2") == 0 ||
               (std::strcmp(value, "on") == 0 && !bb_env_off("BB_SHADER_V2_COMPUTE"));
    }();
    return enabled;
}

Generated Generate(const Shader::Info& info, std::span<const u32> code, u32 user_data_binding,
                   const GcnV2::Spirv::VertexStageInfo* vertex_info,
                   const GcnV2::Spirv::FragmentStageInfo* fragment_info, bool buffer_offsets) {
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
        GcnV2::Translate(code, stage, vertex_info != nullptr ? &vertex_info->exports : nullptr, 0,
                         nullptr, user_data_binding, nullptr, nullptr,
                         vertex ? vertex_info : nullptr,
                         vertex ? nullptr : fragment_info, info.ud_mask.mask, vertex,
                         buffer_offsets);
    if (!translation.ok) {
        result.reason = translation.reason;
        Note(false, result.reason);
        return result;
    }
    if (!GcnV2::Slice::ProgramCompatible(translation.ir, translation.plan, stage, result.reason)) {
        Note(false, result.reason);
        return result;
    }
    for (const auto& mem : translation.ir.mem) {
        if (mem.kind == GcnV2::Ir::MemKind::Interp && mem.attr < 32) {
            result.interp.inputs |= 1u << mem.attr;
            if (fragment_info != nullptr) {
                result.interp.locations[mem.attr] = fragment_info->inputs[mem.attr].location;
            }
        }
    }
    if (!BindablePlan(translation.plan, result.reason)) {
        Note(false, result.reason);
        return result;
    }
    // The descriptor layout of the module, exactly as the SPIR-V generator decorated it: one
    // descriptor per Plan resource at its stage's binding range, plus the stage's own index
    // into PushData::buf_offsets for a buffer bound below its base address. The vertex range
    // sits above the old backend's, so a mixed pair's old stage cannot alias it.
    for (const auto& resource : translation.plan.resources) {
        using ResourceKind = GcnV2::Plan::ResourceKind;
        if (resource.kind == ResourceKind::Constant) {
            // S_LOAD through a table pointer in the user data: the module reads the guest range
            // at the SMRD offsets, so the binder needs the pointer's flat index and the extent
            // the traced accesses cover (offset of the first dword, then the loaded words).
            DescriptorBinding descriptor{};
            descriptor.binding = Shader::AbiV2::ResourceBinding(vertex, resource.slot);
            descriptor.offset_index = Shader::AbiV2::BufferOffsetIndex(vertex, resource.slot);
            descriptor.kind = DescriptorKind::Constants;
            descriptor.dwords = u8(resource.dwords);
            descriptor.source[0] = resource.root;
            descriptor.immediate[0] = resource.offset;
            result.descriptors.push_back(descriptor);
            continue;
        }
        if (resource.kind != ResourceKind::Buffer && resource.kind != ResourceKind::Image &&
            resource.kind != ResourceKind::Sampler) {
            continue; // refused by BindablePlan
        }
        DescriptorBinding descriptor{};
        descriptor.binding = Shader::AbiV2::ResourceBinding(vertex, resource.slot);
        descriptor.offset_index = Shader::AbiV2::BufferOffsetIndex(vertex, resource.slot);
        descriptor.kind = resource.kind == ResourceKind::Buffer ? DescriptorKind::StorageBuffer
                          : resource.kind == ResourceKind::Image ? DescriptorKind::SampledImage
                                                                 : DescriptorKind::Sampler;
        descriptor.dwords = u8(resource.dwords);
        descriptor.usage = u16(resource.usage);
        descriptor.sampler_edits = resource.sampler_edits;
        for (u32 i = 0; i < resource.dwords && i < 8; ++i) {
            const auto& source = resource.sources[i];
            if (source.table) {
                // A V#/T#/S# in a constant table: source.root is the user-data SGPR holding the
                // 64-bit table pointer, source.offset the byte offset of this dword in it. The
                // binder reads the word from guest memory (the old SRT walker's read).
                descriptor.source[i] = source.root;
                descriptor.table_offset[i] = source.offset;
                descriptor.table_mask |= u8(1u << i);
            } else if (source.kind == GcnV2::Plan::RefKind::UserData) {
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

namespace {

/// The vertex-stage part of PairCompatible: what the v2 vertex module models of the draw's
/// vertex state. The same check gates a VS/PS pair and a depth-only pair (a draw with no
/// fragment program), so the two cannot drift apart.
bool VertexStageCompatible(const Shader::RuntimeInfo& vs_runtime, std::string& reason) {
    const auto& v = vs_runtime.hw.vs;
    // The v2 vertex module emits the fetch inputs, the prologue's v0..v3, the old epilogue
    // and the POS1..3 exports the draw's PA_CL_VS_OUT_CNTL maps (point size, layer, viewport
    // index, clip/cull distances). The GCN-only edge/kill/cut flags have no Vulkan output; a
    // draw that actually exported one does not run through the old path either, so dropping
    // them is not observed. Only what v2 still does not model keeps the pair old.
    if (v.user_clip_plane_mask != 0) {
        reason = "vs_clip_planes";
        return false;
    }
    // Draws whose output map exports clip distances on a host without them never reach this
    // gate with a v2 vertex module: BuildVertexStageInfo refuses to build one (the module
    // would write the built-in the old path lowers to fragment inputs).
    if (v.motion_vectors) {
        reason = "vs_motion";
        return false;
    }
    reason.clear();
    return true;
}

} // namespace

bool PairCompatibleVertex(const Shader::Info& vs, const Shader::RuntimeInfo& vs_runtime,
                          std::string& reason) {
    if (vs.hw_stage != Shader::HwStage::Vertex) {
        reason = "stage";
        return false;
    }
    return VertexStageCompatible(vs_runtime, reason);
}

bool PairCompatible(const Shader::Info& vs, const Shader::RuntimeInfo& vs_runtime,
                    const Shader::Info& fs, const Shader::RuntimeInfo& fs_runtime,
                    std::span<const Shader::PsColorBuffer> fs_key_colors,
                    const Shader::Profile& profile, u32 v2_stages,
                    const FragmentInterface& v2_fs_iface, std::string& reason) {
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
    if (v2_vs && !VertexStageCompatible(vs_runtime, reason)) {
        return false;
    }
    if (!v2_fs) {
        reason.clear();
        return true;
    }
    // Pairs the verify pass still shows above max |d| 1 stay on the old module by name until each
    // is understood: 24042a9b/babda34d and 44072322/cfa96da9 diverge by one code (an arithmetic
    // difference the gates2 pass left to its own task), and 8cbc58fa/2eacb983 is enabled by the
    // fragment input layout but grows to 12-20 % of the float history target (max 1.11) although
    // its input binding matches the old module (Location 1, smooth, vec4). This is a targeted
    // refusal of the observed pairs, not a gate on the interpolation layout.
    static constexpr std::array<std::array<u64, 2>, 3> verify_diff_pairs{{
        {0x24042a9bu, 0xbabda34du},
        {0x44072322u, 0xcfa96da9u},
        {0x8cbc58fau, 0x2eacb983u},
    }};
    for (const auto& pair : verify_diff_pairs) {
        if (vs.pgm_hash == pair[0] && fs.pgm_hash == pair[1]) {
            reason = "pair_verify_diff";
            return false;
        }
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
    // The v2 module reproduces the old prologue's SPI_PS_INPUT_ADDR allocations in its entry
    // VGPRs (pos_xyz = FragCoord, pos_w = 1/w, front face, ancillary, sample coverage) and the
    // barycentrics the program's V_INTERP_P2 reads. The fixed-point position slot is the one
    // allocation the old prologue does not write either; such a pair keeps the old module.
    if (f.addr_flags.pos_fixed_pt_ena) {
        reason = "fs_pos_fixed";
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
    // The module reads its VINTRP attributes at the location of the SPI_PS_INPUT_CNTL slot
    // (the old backend's OFFSET); a module built for another slot layout does not name the same
    // vertex output. A preloaded program's Info stores only its persistent prefix, so its
    // `loads` mask is empty: the module's own input list is what has to be checked here.
    for (u32 i = 0; i < 32; ++i) {
        if ((v2_fs_iface.inputs & (1u << i)) == 0) {
            continue;
        }
        if (i >= f.num_inputs) {
            reason = "fs_input_slot";
            return false;
        }
        const auto& input = f.inputs[i];
        if (v2_fs_iface.locations[i] != input.param_index) {
            reason = "fs_input_location";
            return false;
        }
        // Only an attribute the old module loads is one it declares; an attribute it does not
        // read needs no qualifier here. A preloaded program's Info is its persistent prefix
        // only, so its mask and qualifiers are empty together.
        if (!fs.loads.GetAny(Shader::IR::Attribute(u32(Shader::IR::Attribute::Param0) + i))) {
            continue;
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
        if (cb >= fs_key_colors.size()) {
            reason = "fs_color_key";
            return false;
        }
        const auto& color = fs_runtime.hw.fs.color_buffers[cb];
        // An export format of Zero (the SPI_SHADER_COL_FORMAT nibble) means the draw drops this
        // target's export, as the old frontend does. That is accepted only for the dummy V# such
        // a draw carries (an invalid data format: the renderer makes a placeholder image, no
        // attachment is written); a zero format over a real V# would leave the module storing
        // its previous (undefined) output value into a live attachment, so it stays refused.
        // The format comes from the pipeline key: the runtime info's copy is normalized away on
        // hosts without the unorm fixup (RuntimeInfo::NormalizeColorBuffers).
        if (color.export_format == ::Gcn::ShaderExportFormat::Zero) {
            if (fs_key_colors[cb].data_format == ::Gcn::DataFormat::FormatInvalid) {
                continue;
            }
            reason = "fs_color_zero_target";
            return false;
        }
        // The module writes float components: uncompressed 32-bit layouts, and the compressed
        // 16-bit targets whose pair is unpacked by the format the draw selects (a specialization
        // constant, spirv_memory.cpp UnpackColor16). The integer 16-bit targets keep integer
        // attachment types the module's float outputs do not model. The gate cannot see whether
        // an instruction is compressed (that is instruction state), so an uncompressed export
        // with a 16-bit format is admitted too; the module then writes nothing, as the old
        // BB_SPEC_CONST path does.
        switch (color.export_format) {
        case ::Gcn::ShaderExportFormat::ABGR_32:
        case ::Gcn::ShaderExportFormat::R_32:
        case ::Gcn::ShaderExportFormat::GR_32:
        case ::Gcn::ShaderExportFormat::AR_32:
        case ::Gcn::ShaderExportFormat::ABGR_FP16:
        case ::Gcn::ShaderExportFormat::ABGR_UNORM16:
        case ::Gcn::ShaderExportFormat::ABGR_SNORM16:
            break;
        default:
            // One line per (program, format) the gate does not model, bounded: the reason alone
            // does not say whether the target is an integer 16-bit one or a disabled export.
            {
                static std::mutex color_mutex;
                static std::set<std::tuple<u64, u32, u32, u32>> color_seen;
                std::scoped_lock color_lock{color_mutex};
                const auto key = std::tuple<u64, u32, u32, u32>{
                    fs.pgm_hash, u32(color.export_format), u32(color.data_format),
                    u32(color.num_format)};
                if (color_seen.size() < 24 && color_seen.insert(key).second) {
                    std::printf("V2 off: color format: ps %016llx export %u data %u number %u\n",
                                static_cast<unsigned long long>(fs.pgm_hash),
                                u32(color.export_format), u32(color.data_format),
                                u32(color.num_format));
                }
            }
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
