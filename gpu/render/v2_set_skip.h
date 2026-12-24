// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_V2_SET_CENSUS=1 measures how often a draw binds the same descriptor
// set as the draw before it; BB_V2_SET_SKIP (default off, =1 on) reuses a draw's whole binding
// when every v2 stage of the same pipeline resolves to the identical set. The reused descriptor
// writes and infos stay in the DrawBindingContext (they are only recorded once per draw, the
// arrays are not cleared); the flat user data and the push constants are refreshed per draw and
// the per-draw side effects (image flags, barriers, bound ranges) are replayed.
#pragma once

#include <span>

#include "common/types.h"
#include "shim/bb_env.h"
#include "textures/types.h"

// The real Shader namespace is global (shader/resource.h), not Vulkan::Shader: a nested
// declaration here would shadow it for every unqualified `Shader::` use in the render code.
namespace Shader {
struct PushData;
}

// S# (shader/resource.h includes gcn/sharps.h); only a const reference in the interface.
namespace Gcn {
struct Sampler;
}

// Global, like Shader (buffers/buffer.h): a Vulkan::VideoCore would shadow it for every
// unqualified `VideoCore::` use in the render code.
namespace VideoCore {
struct Buffer;
}

namespace Vulkan {

class Pipeline;

namespace V2SetSkip {

/// BB_V2_SET_CENSUS=1: the hooks below record descriptor sets and compare them per draw.
inline bool CensusEnabled() {
    static const bool on = bb_env_on("BB_V2_SET_CENSUS") != 0;
    return on;
}
/// BB_V2_SET_SKIP: default off (the measured gain is ~0.1 us/draw), =1 reuses an identical stage set.
inline bool SkipEnabled() {
    static const bool on = bb_env_on("BB_V2_SET_SKIP") != 0;
    return on;
}

/// The kinds a plan slot resolves to. Encoded without the v2 plan headers so this module does not
/// depend on them (the binders pass the value through).
enum class SlotKind : u8 {
    Image,
    Sampler,
    StorageImage,
    Buffer,
    StorageBuffer,
    Constants,
    Gds,
};

/// A new BindResources call: the serial the reuse predicate and the capture agree on.
void BeginDraw(void* ctx, const Pipeline& pipeline);

/// One v2 stage of the draw begins: the program and its flattened user data.
void StageBegin(u32 stage_index, u64 pgm_hash, std::span<const u32> flat);

/// A plan descriptor's raw dwords after Resolve, and (buffers only) the resolved binding with the
/// generations it rests on: `resolved` is a hash of the chosen buffer/offset/size/ring and the
/// memory generations, 0 for the kinds that are not buffers.
void NoteDescriptor(u32 stage_index, SlotKind kind, u32 binding, bool readable,
                    std::span<const u32> words, bool from_table, u64 resolved);

/// A plan slot the census cannot describe by words (a constant table, a GDS window): counted as a
/// non-reusable kind.
void NoteOther(u32 stage_index, SlotKind kind, u32 binding);

/// The image a sampled descriptor was bound to (`valid` false: a null/unreadable descriptor).
void NoteImageUse(u32 stage_index, VideoCore::ImageId id, const void* backing, VAddr address,
                  u64 size, u64 generation, const VideoCore::SubresourceRange& range, bool valid);

/// The sampler a Sampler descriptor got from the cache (the processed S# and its lod bias); the
/// replay calls the cache again so an evicted sampler can never leave a stale handle behind.
void NoteSamplerUse(u32 stage_index, const Gcn::Sampler& sharp, bool depth, float extra_lod_bias);

/// This stage cannot be reused safely (a bind whose result the skipped path cannot reproduce).
void MarkStageUnreusable(u32 stage_index);

/// The V# binding a buffer descriptor resolved to (ring or guest/cache range).
void NoteBufferUse(u32 stage_index, const VideoCore::Buffer* buffer, u64 descriptor_offset,
                   u64 guest_size, VAddr guest, u64 tick, u64 epoch, u64 generation, u32 ring,
                   u64 ring_offset, u32 ring_size, u32 buffer_index, u8 offset_index, u8 adjust,
                   bool bound, bool reusable);

/// The stage's bind is done: keep its slots, the descriptor infos it wrote and the ctx slice it
/// appended for the next draw (`image_infos`/`buffer_infos`: the ctx arrays' data pointers).
void CaptureStage(u32 stage_index, const void* image_infos, u32 image_begin, u32 image_count,
                  const void* buffer_infos, u32 buffer_begin, u32 buffer_count, u32 write_begin,
                  u32 write_count, bool uses_dma, u64 lod_bias, bool force_aniso, u64 ta_bc);

/// The draw's binding phase is done: compare its stages with the previous draw's and count.
/// `compute`: dispatches are counted apart from draws.
void FinishDraw(const Pipeline& pipeline, bool compute, const Shader::PushData& push);

/// Print the BB_V2_SET_SKIP reuse counters (called once per 2^20 reuse checks).
void PrintSkipStats();

} // namespace V2SetSkip
} // namespace Vulkan
