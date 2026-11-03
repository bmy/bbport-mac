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

/// Translates one program with the v2 chain and applies the program-only slice gate. The old
/// Info is read only to reject programs whose old form needs descriptors or a fetch shader.
/// `user_data_binding` selects which stage's record the module reads; `subgroup_size` is the wave
/// the runtime creates the pipeline with (the translator refuses anything but 64).
[[nodiscard]] Generated Generate(const Shader::Info& info, std::span<const u32> code,
                                 u32 user_data_binding = UserDataBindingFragment,
                                 u32 subgroup_size = 0);

/// The pipeline key's stage hash of a v2 module: the old permutation hashes never select it,
/// and two v2 programs of different hashes never share a pipeline.
[[nodiscard]] u64 StageHash(u64 pgm_hash, u32 sw_stage);

/// The draw-state half of the gate: a v2 VS/PS pair is equivalent to the old one only when the
/// old epilogues, interpolation mapping and color exports are the identity this slice emits.
[[nodiscard]] bool PairCompatible(const Shader::Info& vs, const Shader::RuntimeInfo& vs_runtime,
                                  const Shader::Info& fs, const Shader::RuntimeInfo& fs_runtime,
                                  const Shader::Profile& profile, u32 v2_stages,
                                  std::string& reason);

/// Statistics: a pair was bound to v2 modules, or refused for `reason` after both modules existed.
void NotePair(bool used, std::string reason);
void PrintSummary();

} // namespace Vulkan::ShaderV2
