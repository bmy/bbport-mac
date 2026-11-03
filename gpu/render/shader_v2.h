// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, runtime slice 1: BB_SHADER_V2=on (default off) plus BB_SHADER_V2_ALLOW
// (a comma/space separated list of program hashes in hex, or "all"). A program is translated by
// v2 only when it fits ShaderV2::Generate; a VS/PS pair is bound to v2 modules only when both
// stages have one and ShaderV2::PairCompatible accepts the draw state. Everything else keeps the
// old translator and its pipeline cache (the fallback), counted by reason.
#pragma once

#include <array>
#include <span>
#include <string>
#include <vector>

#include "common/types.h"

namespace Shader {
struct Info;
struct Profile;
struct RuntimeInfo;
} // namespace Shader

namespace GcnV2::Spirv {
struct VertexStageInfo;
} // namespace GcnV2::Spirv

namespace Vulkan::ShaderV2 {

/// The v2 resources bind above the old backend's sequential layout: a mixed pair keeps the old
/// stage at 0.., so Plan slots would otherwise alias its descriptors (bbport has no
/// VertexUnifiedBase).
inline constexpr u32 BindingBase = 4096;

/// BB_SHADER_V2=on / =verify (shadow is handled by ShaderV2Shadow; any other value: off).
/// "verify" is "on" plus the per-draw old/v2 comparison (shader_v2_verify.h).
[[nodiscard]] bool Enabled();

/// BB_SHADER_V2=verify: the draws bound to v2 modules are also drawn with the old pipeline into
/// scratch targets and compared pixel by pixel.
[[nodiscard]] bool Verify();

/// The next pipeline selection keeps the old modules even under Enabled(): the verify path asks
/// for the pipeline the same draw would have used without v2.
void ForceOldSelection(bool on);
[[nodiscard]] bool OldSelectionForced();

/// BB_SHADER_V2_ALLOW contains this program hash ("all" accepts every one).
[[nodiscard]] bool Allowed(u64 pgm_hash);

/// The v2 ABI: set 0, binding = plan slot for resources; the draw's flattened user data is a
/// storage buffer. The bindings are far above the old backend's range (PS from 0, VS from 192),
/// so a v2 stage's layout never aliases the old path's descriptors.
enum class DescriptorKind : u8 {
    StorageBuffer,
    Constants, ///< a guest buffer at the user-data table pointer (S_LOAD through an address)
    SampledImage,
    StorageImage,
    Sampler,
};

/// One draw-time descriptor of a v2 module: where the dwords of its V#/T#/S# come from. The
/// dwords are read from the stage's flattened user data at `source[i]` (a flat dword index), or
/// are the immediate bits in `immediate[i]`; the binder rebuilds the sharp and binds a Vulkan
/// object. Resources the binder cannot rebuild (a table, a buffer) are refused by the gate.
struct DescriptorBinding {
    static constexpr u32 FlatNone = 0xFFFFFFFFu;
    u32 binding = 0;
    DescriptorKind kind = DescriptorKind::StorageBuffer;
    u8 dwords = 0;
    u16 usage = 0; ///< GcnV2::Plan::ResourceUsage bits (arrayed, compare, gather-lz)
    u32 sampler_edits = 0; ///< GcnV2::Plan::SamplerEdit bits of the S#
    std::array<u32, 8> source{};
    std::array<u32, 8> immediate{};
};

inline constexpr u32 UserDataBindingVertex = 65534;
inline constexpr u32 UserDataBindingFragment = 65535;

/// The user-data binding of a software stage (u32(Shader::SwStage)); the vertex stage has its
/// own because both stages of a draw bind different records at the same time.
[[nodiscard]] u32 UserDataBinding(u32 sw_stage);

struct Generated {
    bool ok = false;
    std::string reason; ///< refusal class when !ok
    std::vector<u32> spirv;
    std::vector<DescriptorBinding> descriptors; ///< Plan resources (empty in this slice)
    u32 user_data_binding = UserDataBindingFragment;
};

/// The vertex program's draw state as the v2 VS module needs it: the fetch shader's attributes
/// (locations, types, conversions), the old prologue's VGPR ids and the old epilogue's flags.
/// Returns false with `reason` when that state cannot be reproduced (a fetch shader that does
/// not decode, a base-vertex register the fetch shader disagrees about, an sRGB attribute).
/// Every field is module content and belongs to the module and pipeline keys.
[[nodiscard]] bool BuildVertexStageInfo(const Shader::Info& info,
                                        const Shader::RuntimeInfo& runtime,
                                        const Shader::Profile& profile,
                                        GcnV2::Spirv::VertexStageInfo& out,
                                        std::string& reason);

/// The hash of the fields above: the v2 module of one program differs per vertex state.
[[nodiscard]] u64 VertexStageHash(const GcnV2::Spirv::VertexStageInfo& info);

/// Counts a module refusal the caller found before Generate (the same counters and summary as
/// Generate's own refusals).
void NoteRefusal(std::string reason);

/// Translates one program with the v2 chain and applies the program-only slice gate. The old
/// Info is read only to reject programs whose old form needs descriptors (`BindablePlan`).
/// `user_data_binding` selects which stage's record the module reads; `vertex` is the draw
/// state of a Stage::Vertex program (null for the other stages and for synthetic modules).
[[nodiscard]] Generated Generate(const Shader::Info& info, std::span<const u32> code,
                                 u32 user_data_binding = UserDataBindingFragment,
                                 const GcnV2::Spirv::VertexStageInfo* vertex = nullptr);

/// The pipeline key's stage hash of a v2 module: the old permutation hashes never select it,
/// and two v2 programs (or one program with different vertex state) never share a pipeline.
[[nodiscard]] u64 StageHash(u64 pgm_hash, u32 sw_stage, u64 stage_state = 0);

/// The draw-state half of the gate: a v2 VS/PS pair is equivalent to the old one only when the
/// old epilogues, interpolation mapping and color exports are the identity this slice emits.
[[nodiscard]] bool PairCompatible(const Shader::Info& vs, const Shader::RuntimeInfo& vs_runtime,
                                  const Shader::Info& fs, const Shader::RuntimeInfo& fs_runtime,
                                  const Shader::Profile& profile, u32 v2_stages,
                                  std::string& reason);

/// Statistics: a pair was bound to v2 modules, or refused for `reason` after both modules existed.
void NotePair(bool used, std::string reason);

/// Per-program-pair draw counts of the pair gate; the top pairs, with their dominant reason, are
/// printed every 10 s because a run stopped by the benchmark wrapper loses the exit summary.
void NotePairDraw(u64 vs_hash, u64 ps_hash, std::string reason);

/// Why a v2 module was not generated for this StageHash key (once per key); empty when it was.
void NoteModuleRefusal(u64 stage_hash, std::string reason);
[[nodiscard]] std::string ModuleRefusal(u64 stage_hash);

void PrintSummary();

} // namespace Vulkan::ShaderV2
