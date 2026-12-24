// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the pipeline cache on disk (render/blob_store.h). Every translated permutation
// is stored as its SPIR-V ("<program hash>_<index>") and its metadata (the specialization and
// Info, by permutation hash); every pipeline as its key and what recreating it needs. At start
// the pipelines are preloaded (PipelineCache::WarmUp). Entries written by another build or for
// another GPU, or damaged, make the whole cache be rebuilt.
#pragma once

#include <vector>

#include "common/hash.h"
#include "common/types.h"
#include "render/pipeline.h"

namespace Shader {
struct Info;
struct StageSpecialization;
} // namespace Shader

namespace Vulkan::PipelineStore {

/// Increment the one whose layout changes.
#ifdef __APPLE__
// bbport: the Mac's own numbers, kept above the Linux ones; bump the Mac's on a Linux change too.
constexpr u32 ShaderBinaryVersion = 28u; // bbport: upstream's VertexStart (25) over the macOS motion slot
#else
constexpr u32 ShaderBinaryVersion = 25u; // the vertex stage at a fixed binding start (VertexStart)
#endif
constexpr u32 ShaderMetaVersion = 8u;    // the object motion buffer addresses (bbport: the Metal
                                         // work's max tess level is in RuntimeInfo's padding)
// bbport: the same on macOS (the motion slot is in the shaders, ShaderBinaryVersion; an old key
// with motion in slot 7 is never selected), so a recipe pack stamped 7 stays valid there.
constexpr u32 PipelineKeyVersion = 7u;   // 7: GraphicsPipelineKey::v2_stages + v2_backing
/// BB_SHADER_V2 module layout in the cache (descriptors, SPIR-V and the key's fields): bump when
/// the v2 translator's output or the descriptor record changes. The key of a v2 stage mixes it
/// in, so a bump makes the old modules and the pipeline keys naming them stale (they are skipped
/// and translated again), without discarding the old translator's cache.
constexpr u32 ShaderV2ModuleVersion = 17u;

/// The key of a v2 module: the stage hash (program, stage, draw state) plus the module version.
/// This is also the stage hash written into GraphicsPipelineKey, so a pipeline key names the
/// exact module it was built from.
[[nodiscard]] inline u64 ShaderV2ModuleKey(u64 stage_hash) {
    return HashCombine(stage_hash, 0x7632000000000000ull | ShaderV2ModuleVersion);
}

/// A v2 module read from or written to the cache. `key` is ShaderV2ModuleKey's value.
struct V2Module {
    u64 key{};
    std::vector<ShaderV2::DescriptorBinding> descriptors;
    std::vector<u32> spirv;
    ShaderV2::FragmentInterface interp;
};

void SaveCompute(const ComputePipelineKey& key, const ComputePipeline::SerializationSupport& sdata);
void SaveGraphics(const GraphicsPipelineKey& key, u64 hash,
                  const GraphicsPipeline::SerializationSupport& sdata);
void SaveShaderMeta(const Shader::Info& info, const Shader::StageSpecialization& spec,
                    u64 perm_hash, size_t perm_idx);
void SaveShaderBinary(std::vector<u32>&& spv, u64 pgm_hash, size_t perm_idx);
/// The inputs of a permutation's compilation (shader_capture.h TakeInput).
void SaveShaderInput(std::vector<u8>&& input, u64 pgm_hash, size_t perm_idx);

/// BB_SHADER_V2=on: a module the v2 translator generated, keyed by ShaderV2ModuleKey of the
/// stage hash the selection used (pipeline_compile.cpp CompileV2Module).
void SaveShaderV2Module(const Shader::Info& info, u32 sw_stage, u64 stage_state,
                        std::vector<u32>&& spirv,
                        const std::vector<ShaderV2::DescriptorBinding>& descriptors,
                        const ShaderV2::FragmentInterface& interp);
/// Reads one cache entry (WarmUp). False: another module version (the modules are translated
/// again); a damaged entry throws Serialization::CorruptData and the cache is rebuilt.
[[nodiscard]] bool ParseShaderV2Module(std::vector<u8>&& data, V2Module& module);

} // namespace Vulkan::PipelineStore
