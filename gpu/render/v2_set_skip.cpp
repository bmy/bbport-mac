// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/v2_set_skip.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "memory/dirty_tracker.h"
#include "render/raster_internal.h"
#include "render/shader_v2.h"
#include "render/v2_bind_tables.h"
#include "shader/backend/bindings.h"
#include "shader/resource.h"
#include "shim/bb_env.h"
#include "textures/image.h"
#include "textures/texture_cache.h"

namespace Vulkan::V2SetSkip {

namespace {

constexpr u32 MaxSlots = 96;
constexpr u32 MaxStages = 6;
constexpr u32 NumBuckets = 9;

u64 Mix(u64 h, u64 v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h * 0xFF51AFD7ED558CCDull;
}

// ---------------------------------------------------------------------------------------------
// Census

struct Slot {
    u64 words = 0;    ///< kind, binding, table flag and the resolved dwords
    u64 resolved = 0; ///< buffers: the binding choice and the generations it rests on
    u8 kind = 0;
    bool readable = false;
};

struct CensusStage {
    bool valid = false;
    bool table = false;
    u64 pgm = 0;
    u32 count = 0;
    u64 flat = 0;
    std::array<Slot, MaxSlots> slots;
};

struct CensusDraw {
    const void* pipeline = nullptr;
    u64 push = 0;
    std::array<CensusStage, MaxStages> stages;
};

// ---------------------------------------------------------------------------------------------
// Reuse memo (BB_V2_SET_SKIP)

struct SlotMemo {
    std::array<u32, 8> words{};
    u8 kind = 0;
    u8 dwords = 0;
    u8 readable = 0;
    u8 has_use = 0;
    u32 binding = 0;
    u32 use = 0; ///< index into StageMemo::images or ::buffers
    /// A Sampler descriptor: the processed S# and lod bias its VkSampler was built from, and
    /// the descriptor entry the previous draw wrote (the replay rebuilds the sampler).
    Gcn::Sampler sampler{};
    float sampler_lod = 0.0f;
    u8 sampler_depth = 0;
    u8 sampler_valid = 0;
    vk::DescriptorImageInfo image_info{};
};

struct ImageMemo {
    VideoCore::ImageId id;
    const void* backing = nullptr;
    VAddr address = 0;
    u64 size = 0;
    u64 generation = 0;
    VideoCore::SubresourceRange range{};
    vk::DescriptorImageInfo info{};
    bool valid = false;
};

struct BufferMemo {
    const VideoCore::Buffer* buffer = nullptr;
    u64 offset = 0;      ///< descriptor offset
    u64 guest_size = 0;  ///< the guest range the draw reads
    VAddr guest = 0;
    u64 tick = 0, epoch = 0, generation = 0;
    u64 ring_offset = 0;
    u32 ring = ~0u;
    u32 ring_size = 0;
    u32 buffer_index = ~0u;
    u8 offset_index = 0;
    u8 adjust = 0;
    bool bound = false;    ///< a bound_buffers entry
    bool reusable = false; ///< the cache memo answer is reproducible
    vk::DescriptorBufferInfo info{};
};

struct StageMemo {
    bool valid = false;
    bool reusable = false;
    const void* ctx = nullptr;
    const Pipeline* pipeline = nullptr;
    u64 serial = 0;
    u64 pgm = 0;
    u64 lod_bias = 0;
    u64 ta_bc = 0;
    bool force_aniso = false;
    bool uses_dma = false;
    u32 image_begin = 0, image_count = 0;
    u32 buffer_begin = 0, buffer_count = 0; ///< buffer_begin is the stage's flat SSBO
    u32 write_begin = 0, write_count = 0;
    std::vector<SlotMemo> slots;
    std::vector<ImageMemo> images;
    std::vector<BufferMemo> buffers;
};

struct Scratch {
    u32 stage = ~0u;
    u64 pgm = 0;
    bool table = false;
    std::vector<SlotMemo> slots;
    std::vector<ImageMemo> images;
    std::vector<BufferMemo> buffers;
};

struct State {
    CensusDraw cur;
    CensusDraw prev;
    bool cur_active = false;
    u64 run = 0;

    const void* ctx = nullptr;
    const Pipeline* pipeline = nullptr;
    u64 serial = 0;
    const Pipeline* plan_pipeline = nullptr;
    std::array<bool, MaxStages> plan_reusable{};
    Scratch scratch;
    std::array<StageMemo, MaxStages> memo;
};

State& ThreadState() {
    // On the heap: static TLS is carved out of every guest thread's stack (PITFALLS).
    static thread_local std::unique_ptr<State> state;
    if (!state) {
        state = std::make_unique<State>();
    }
    return *state;
}

std::atomic<u64> draws{0}, compute_draws{0}, same_pipeline{0}, same_images{0}, same_buffers{0},
    full_set{0}, userdata_only{0}, table_draws{0}, stages_total{0}, stages_match{0};
std::atomic<u64> runs[NumBuckets];

} // namespace

// The reuse counters are read from the Rasterizer members below, so they stay in the named
// namespace.
std::atomic<u64> skip_calls{0}, skip_reused{0}, skip_bail_serial{0}, skip_bail_plan{0},
    skip_bail_stages{0}, skip_bail_shape{0}, skip_bail_misc{0}, skip_bail_image{0},
    skip_bail_buffer{0};

namespace {

void PrintSkip() {
    const u64 calls = skip_calls.load(std::memory_order_relaxed);
    if (calls == 0) {
        return;
    }
    const u64 reused = skip_reused.load(std::memory_order_relaxed);
    std::printf("V2 set skip: reused %llu of %llu v2 stages (%.1f%%); bail: serial %llu plan %llu "
                "stages %llu shape %llu misc %llu image %llu buffer %llu\n",
                (unsigned long long)reused, (unsigned long long)calls,
                100.0 * double(reused) / double(calls),
                (unsigned long long)skip_bail_serial.load(std::memory_order_relaxed),
                (unsigned long long)skip_bail_plan.load(std::memory_order_relaxed),
                (unsigned long long)skip_bail_stages.load(std::memory_order_relaxed),
                (unsigned long long)skip_bail_shape.load(std::memory_order_relaxed),
                (unsigned long long)skip_bail_misc.load(std::memory_order_relaxed),
                (unsigned long long)skip_bail_image.load(std::memory_order_relaxed),
                (unsigned long long)skip_bail_buffer.load(std::memory_order_relaxed));
}


void CountRun(u64 length) {
    u32 bucket = 0;
    if (length >= 2) bucket = 1;
    if (length >= 3) bucket = 2;
    if (length >= 4) bucket = 3;
    if (length >= 5) bucket = 4;
    if (length >= 9) bucket = 5;
    if (length >= 17) bucket = 6;
    if (length >= 33) bucket = 7;
    if (length >= 65) bucket = 8;
    runs[bucket].fetch_add(1, std::memory_order_relaxed);
}

void Print(const State& state) {
    const u64 n = draws.load(std::memory_order_relaxed);
    if (n == 0) {
        return;
    }
    const auto pct = [n](u64 v) { return double(v) * 100.0 / double(n); };
    const u64 stages = stages_total.load(std::memory_order_relaxed);
    std::printf("V2 set census: draws %llu (compute %llu), pipe %.1f%%, T#/S# %.1f%%, "
                "V#+gen %.1f%%, set %.1f%%, userdata-only %.1f%%, table draws %llu, "
                "stages match %.1f%%, running run %llu\n",
                (unsigned long long)n,
                (unsigned long long)compute_draws.load(std::memory_order_relaxed),
                pct(same_pipeline.load(std::memory_order_relaxed)),
                pct(same_images.load(std::memory_order_relaxed)),
                pct(same_buffers.load(std::memory_order_relaxed)),
                pct(full_set.load(std::memory_order_relaxed)),
                pct(userdata_only.load(std::memory_order_relaxed)),
                (unsigned long long)table_draws.load(std::memory_order_relaxed),
                stages ? 100.0 * double(stages_match.load(std::memory_order_relaxed)) / double(stages)
                       : 0.0,
                (unsigned long long)state.run);
    std::printf("V2 set census runs: 1:%llu 2:%llu 3:%llu 4:%llu 5-8:%llu 9-16:%llu 17-32:%llu "
                "33-64:%llu 65+:%llu\n",
                (unsigned long long)runs[0].load(std::memory_order_relaxed),
                (unsigned long long)runs[1].load(std::memory_order_relaxed),
                (unsigned long long)runs[2].load(std::memory_order_relaxed),
                (unsigned long long)runs[3].load(std::memory_order_relaxed),
                (unsigned long long)runs[4].load(std::memory_order_relaxed),
                (unsigned long long)runs[5].load(std::memory_order_relaxed),
                (unsigned long long)runs[6].load(std::memory_order_relaxed),
                (unsigned long long)runs[7].load(std::memory_order_relaxed),
                (unsigned long long)runs[8].load(std::memory_order_relaxed));
}

u64 HashPush(const Shader::PushData& push) {
    u64 h = 0x9E3779B97F4A7C15ull;
    const auto mix_bytes = [&h](const void* data, size_t size) {
        const auto* bytes = static_cast<const u8*>(data);
        for (size_t i = 0; i < size; ++i) {
            h = Mix(h, bytes[i]);
        }
    };
    const std::array<float, 4> transform{push.xoffset, push.yoffset, push.xscale, push.yscale};
    mix_bytes(transform.data(), sizeof(transform));
    mix_bytes(push.ud_regs.data(), sizeof(push.ud_regs));
    mix_bytes(push.buf_offsets.data(), sizeof(push.buf_offsets));
    mix_bytes(&push.motion_param, sizeof(push.motion_param));
    mix_bytes(&push.scene_size, sizeof(push.scene_size));
    return h;
}

/// Whether a stage's plan can be reused by the skip: every descriptor's words come from the
/// flattened user data or the immediate bits (a guest table would have to be re-snapshotted) and
/// none of the bind-time-only kinds (constant tables, the GDS window, storage images) is present.
bool PlanReusable(const Pipeline& pipeline, u32 stage_index) {
    for (const auto& resource : pipeline.V2Descriptors(stage_index)) {
        if (resource.table_mask != 0) {
            return false;
        }
        switch (resource.kind) {
        case ShaderV2::DescriptorKind::StorageBuffer:
        case ShaderV2::DescriptorKind::SampledImage:
        case ShaderV2::DescriptorKind::Sampler:
            break;
        default:
            return false;
        }
    }
    return true;
}

/// The words of a descriptor that lives in the flattened user data or the immediate bits, the
/// same reads ResolveFlat/V2BindTables::Resolve make for that case.
bool FlatWords(const ShaderV2::DescriptorBinding& resource, std::span<const u32> flat,
               std::array<u32, 8>& dwords) {
    bool readable = true;
    for (u32 i = 0; i < resource.dwords && i < dwords.size(); ++i) {
        if (resource.source[i] == ShaderV2::DescriptorBinding::FlatNone) {
            dwords[i] = resource.immediate[i];
        } else if (resource.source[i] < flat.size()) {
            dwords[i] = flat[resource.source[i]];
        } else {
            dwords[i] = 0;
            readable = false;
        }
    }
    return readable;
}

bool ImageReusable(VideoCore::TextureCache& cache, const ImageMemo& use) {
    if (!use.valid) {
        return true; // a null descriptor stays null while its words do
    }
    if (cache.RangeGeneration(use.address, use.size) != use.generation) {
        return false;
    }
    const auto& image = cache.GetImage(use.id);
    return image.backing == use.backing && image.resident_level == 0 &&
           cache.IsUpToDate(use.id);
}

bool BufferReusable(const Rasterizer& rasterizer, const Shader::Info& stage,
                    const BufferMemo& use);

} // namespace

void PrintSkipStats() {
    PrintSkip();
}

void BeginDraw(void* ctx, const Pipeline& pipeline) {
    if (!SkipEnabled() && !CensusEnabled()) {
        return;
    }
    State& state = ThreadState();
    ++state.serial;
    state.ctx = ctx;
    state.pipeline = &pipeline;
    // A plan with a guest table or a bind-time-only slot can never be reused: skip recording its
    // descriptors at all (Bloodborne's programs mostly carry constant tables).
    if (pipeline.V2Stages() != 0 && state.plan_pipeline != &pipeline) {
        state.plan_pipeline = &pipeline;
        for (u32 i = 0; i < MaxStages; ++i) {
            state.plan_reusable[i] = (pipeline.V2Stages() & (1u << i)) != 0 &&
                                     PlanReusable(pipeline, i);
        }
    }
}

void StageBegin(u32 stage_index, u64 pgm_hash, std::span<const u32> flat) {
    if (!CensusEnabled() && !SkipEnabled()) {
        return;
    }
    State& state = ThreadState();
    if (CensusEnabled()) {
        if (!state.cur_active) {
            state.cur = {};
            state.cur_active = true;
        }
        CensusStage& stage = state.cur.stages[stage_index < MaxStages ? stage_index : 0];
        stage = {};
        stage.valid = true;
        stage.pgm = pgm_hash;
        u64 h = Mix(0x9E3779B97F4A7C15ull, flat.size());
        for (const u32 word : flat) {
            h = Mix(h, word);
        }
        stage.flat = h;
    }
    Scratch& scratch = state.scratch;
    if (!SkipEnabled() || stage_index >= MaxStages || !state.plan_reusable[stage_index]) {
        scratch.stage = ~0u;
        return;
    }
    scratch.stage = stage_index;
    scratch.pgm = pgm_hash;
    scratch.table = false;
    scratch.slots.clear();
    scratch.images.clear();
    scratch.buffers.clear();
}

void NoteDescriptor(u32 stage_index, SlotKind kind, u32 binding, bool readable,
                    std::span<const u32> words, bool from_table, u64 resolved) {
    if (!CensusEnabled() && !SkipEnabled()) {
        return;
    }
    State& state = ThreadState();
    if (CensusEnabled() && state.cur_active && stage_index < MaxStages) {
        CensusStage& stage = state.cur.stages[stage_index];
        if (stage.valid && stage.count < MaxSlots) {
            Slot& slot = stage.slots[stage.count++];
            slot.kind = u8(kind);
            slot.readable = readable;
            slot.resolved = resolved;
            u64 h = Mix(0x9E3779B97F4A7C15ull, u64(kind));
            h = Mix(h, binding);
            h = Mix(h, readable ? 1u : 0u);
            h = Mix(h, from_table ? 1u : 0u);
            for (const u32 word : words) {
                h = Mix(h, word);
            }
            slot.words = h;
            stage.table |= from_table;
        } else {
            stage.valid = false;
        }
    }
    if (SkipEnabled() && state.scratch.stage == stage_index) {
        Scratch& scratch = state.scratch;
        if (scratch.slots.size() >= MaxSlots) {
            scratch.table = true;
            return;
        }
        SlotMemo slot;
        slot.kind = u8(kind);
        slot.binding = binding;
        slot.readable = readable ? 1u : 0u;
        slot.dwords = u8(std::min<u32>(u32(words.size()), 8));
        std::copy(words.begin(), words.begin() + slot.dwords, slot.words.begin());
        scratch.slots.push_back(slot);
        scratch.table |= from_table;
    }
}

void NoteOther(u32 stage_index, SlotKind kind, u32 binding) {
    if (!CensusEnabled() && !SkipEnabled()) {
        return;
    }
    State& state = ThreadState();
    if (CensusEnabled() && state.cur_active && stage_index < MaxStages) {
        CensusStage& stage = state.cur.stages[stage_index];
        if (stage.valid && stage.count < MaxSlots) {
            Slot& slot = stage.slots[stage.count++];
            slot.kind = u8(kind);
            slot.words = Mix(Mix(0x9E3779B97F4A7C15ull, u64(kind)), binding);
            stage.table = true;
        } else {
            stage.valid = false;
        }
    }
    if (SkipEnabled() && state.scratch.stage == stage_index) {
        state.scratch.table = true;
    }
}

void NoteImageUse(u32 stage_index, VideoCore::ImageId id, const void* backing, VAddr address,
                  u64 size, u64 generation, const VideoCore::SubresourceRange& range, bool valid) {
    if (!SkipEnabled()) {
        return;
    }
    State& state = ThreadState();
    if (state.scratch.stage != stage_index) {
        return;
    }
    ImageMemo use;
    use.id = id;
    use.backing = backing;
    use.address = address;
    use.size = size;
    use.generation = generation;
    use.range = range;
    use.valid = valid;
    state.scratch.images.push_back(use);
}

void NoteSamplerUse(u32 stage_index, const Gcn::Sampler& sharp, bool depth, float extra_lod_bias) {
    if (!SkipEnabled()) {
        return;
    }
    State& state = ThreadState();
    if (state.scratch.stage != stage_index || state.scratch.slots.empty()) {
        return;
    }
    SlotMemo& slot = state.scratch.slots.back();
    if (slot.kind != u8(SlotKind::Sampler)) {
        return;
    }
    slot.sampler = sharp;
    slot.sampler_lod = extra_lod_bias;
    slot.sampler_depth = depth ? 1u : 0u;
    slot.sampler_valid = 1;
}

void NoteBufferUse(u32 stage_index, const VideoCore::Buffer* buffer, u64 descriptor_offset,
                   u64 guest_size, VAddr guest, u64 tick, u64 epoch, u64 generation, u32 ring,
                   u64 ring_offset, u32 ring_size, u32 buffer_index, u8 offset_index, u8 adjust,
                   bool bound, bool reusable) {
    if (!SkipEnabled()) {
        return;
    }
    State& state = ThreadState();
    if (state.scratch.stage != stage_index) {
        return;
    }
    BufferMemo use;
    use.buffer = buffer;
    use.offset = descriptor_offset;
    use.guest_size = guest_size;
    use.guest = guest;
    use.tick = tick;
    use.epoch = epoch;
    use.generation = generation;
    use.ring = ring;
    use.ring_offset = ring_offset;
    use.ring_size = ring_size;
    use.buffer_index = buffer_index;
    use.offset_index = offset_index;
    use.adjust = adjust;
    use.bound = bound;
    use.reusable = reusable;
    state.scratch.buffers.push_back(use);
}

void MarkStageUnreusable(u32 stage_index) {
    if (!SkipEnabled()) {
        return;
    }
    State& state = ThreadState();
    if (state.scratch.stage == stage_index) {
        state.scratch.table = true;
    }
}

void CaptureStage(u32 stage_index, const void* image_infos, u32 image_begin, u32 image_count,
                  const void* buffer_infos, u32 buffer_begin, u32 buffer_count, u32 write_begin,
                  u32 write_count, bool uses_dma, u64 lod_bias, bool force_aniso, u64 ta_bc) {
    if (!SkipEnabled() || stage_index >= MaxStages) {
        return;
    }
    State& state = ThreadState();
    Scratch& scratch = state.scratch;
    if (scratch.stage != stage_index) {
        return;
    }
    StageMemo& memo = state.memo[stage_index];
    memo.valid = true;
    memo.ctx = state.ctx;
    memo.pipeline = state.pipeline;
    memo.serial = state.serial;
    memo.pgm = scratch.pgm;
    memo.lod_bias = lod_bias;
    memo.ta_bc = ta_bc;
    memo.force_aniso = force_aniso;
    memo.uses_dma = uses_dma;
    memo.image_begin = image_begin;
    memo.image_count = image_count;
    memo.buffer_begin = buffer_begin;
    memo.buffer_count = buffer_count;
    memo.write_begin = write_begin;
    memo.write_count = write_count;
    memo.reusable = !scratch.table && state.pipeline != nullptr &&
                    PlanReusable(*state.pipeline, stage_index) &&
                    scratch.slots.size() == state.pipeline->V2Descriptors(stage_index).size();
    for (const SlotMemo& slot : scratch.slots) {
        if (!slot.readable) {
            memo.reusable = false;
        }
    }
    memo.slots = scratch.slots;
    memo.images = scratch.images;
    memo.buffers = scratch.buffers;
    const auto* ctx_images = static_cast<const vk::DescriptorImageInfo*>(image_infos);
    const auto* ctx_buffers = static_cast<const vk::DescriptorBufferInfo*>(buffer_infos);
    // Pair the image/buffer side-effect records with their slots, in descriptor order, and keep
    // the descriptor entries themselves: the replay re-appends them to the next draw's arrays.
    u32 image_use = 0, buffer_use = 0, info_index = 0;
    for (SlotMemo& slot : memo.slots) {
        if (slot.kind == u8(SlotKind::Sampler)) {
            slot.image_info = ctx_images[image_begin + info_index++];
        } else if (slot.kind == u8(SlotKind::Image) ||
                   slot.kind == u8(SlotKind::StorageImage)) {
            if (image_use < memo.images.size()) {
                slot.has_use = 1;
                slot.use = image_use;
                memo.images[image_use].info = ctx_images[image_begin + info_index];
                ++image_use;
            } else {
                memo.reusable = false;
            }
            ++info_index;
        } else if (slot.kind == u8(SlotKind::StorageBuffer)) {
            if (buffer_use < memo.buffers.size()) {
                slot.has_use = 1;
                slot.use = buffer_use;
                // The stage's first buffer info is its flat record.
                memo.buffers[buffer_use].info = ctx_buffers[buffer_begin + 1 + buffer_use];
                ++buffer_use;
            } else {
                memo.reusable = false;
            }
        }
    }
    if (image_use != memo.images.size() || buffer_use != memo.buffers.size()) {
        memo.reusable = false;
    }
}

void FinishDraw(const Pipeline& pipeline, bool compute, const Shader::PushData& push) {
    if (!CensusEnabled()) {
        return;
    }
    State& state = ThreadState();
    if (compute) {
        compute_draws.fetch_add(1, std::memory_order_relaxed);
        state.cur_active = false;
        return;
    }
    if (!state.cur_active) {
        return;
    }
    state.cur.pipeline = &pipeline;
    state.cur.push = HashPush(push);
    const CensusDraw& cur = state.cur;
    const CensusDraw& prev = state.prev;
    const u64 n = draws.fetch_add(1, std::memory_order_relaxed) + 1;
    const bool pipe = prev.pipeline != nullptr && prev.pipeline == cur.pipeline;
    bool images = pipe;
    bool buffers = pipe;
    bool table = false;
    for (u32 i = 0; i < MaxStages; ++i) {
        if (!cur.stages[i].valid) {
            continue;
        }
        table |= cur.stages[i].table;
        ++stages_total;
        const CensusStage& a = cur.stages[i];
        const CensusStage& b = prev.stages[i];
        bool stage_images = pipe && b.valid && a.pgm == b.pgm && a.count == b.count;
        bool stage_buffers = stage_images;
        for (u32 j = 0; stage_images && j < a.count; ++j) {
            if (a.slots[j].kind != b.slots[j].kind) {
                stage_images = stage_buffers = false;
                break;
            }
            const bool buffer = a.slots[j].kind == u8(SlotKind::Buffer) ||
                                a.slots[j].kind == u8(SlotKind::StorageBuffer);
            if (buffer) {
                if (a.slots[j].words != b.slots[j].words ||
                    a.slots[j].resolved != b.slots[j].resolved) {
                    stage_buffers = false;
                }
            } else if (a.slots[j].words != b.slots[j].words) {
                stage_images = false;
                stage_buffers = false;
            }
        }
        if (pipe && stage_images && stage_buffers) {
            ++stages_match;
        }
        images &= stage_images;
        buffers &= stage_buffers;
    }
    if (pipe) {
        same_pipeline.fetch_add(1, std::memory_order_relaxed);
    }
    if (images) {
        same_images.fetch_add(1, std::memory_order_relaxed);
    }
    if (buffers) {
        same_buffers.fetch_add(1, std::memory_order_relaxed);
    }
    const bool set = images && buffers;
    if (set) {
        full_set.fetch_add(1, std::memory_order_relaxed);
        bool differs = cur.push != prev.push;
        for (u32 i = 0; !differs && i < MaxStages; ++i) {
            differs = cur.stages[i].valid && cur.stages[i].flat != prev.stages[i].flat;
        }
        if (differs) {
            userdata_only.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (table) {
        table_draws.fetch_add(1, std::memory_order_relaxed);
    }
    if (set) {
        ++state.run;
    } else {
        if (state.run != 0) {
            CountRun(state.run);
        }
        state.run = 1;
    }
    state.prev = state.cur;
    state.cur_active = false;
    if ((n & 0xFFFF) == 0) {
        Print(state);
    }
}

} // namespace Vulkan::V2SetSkip

namespace Vulkan {

namespace {

V2SetSkip::SlotKind ExpectedKind(ShaderV2::DescriptorKind kind) {
    switch (kind) {
    case ShaderV2::DescriptorKind::StorageBuffer:
        return V2SetSkip::SlotKind::StorageBuffer;
    case ShaderV2::DescriptorKind::SampledImage:
        return V2SetSkip::SlotKind::Image;
    case ShaderV2::DescriptorKind::Sampler:
        return V2SetSkip::SlotKind::Sampler;
    default:
        return V2SetSkip::SlotKind::Constants;
    }
}

} // namespace

// The predicate and the replay are members: they read the caches and the runtime through the
// rasterizer (the same members the binders use), while the memo lives in the thread state.
bool Rasterizer::V2StageReusable(DrawBindingContext& ctx, const Pipeline& pipeline,
                                 const Shader::Info& stage, u32 stage_index) {
    if (!V2SetSkip::SkipEnabled()) {
        return false;
    }
    const u64 calls = V2SetSkip::skip_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if ((calls & 0xFFFFF) == 0) {
        V2SetSkip::PrintSkipStats();
    }
    if (V2SetSkip::CensusEnabled() || pipeline.IsCompute() || ShaderV2::Verify2()) {
        V2SetSkip::skip_bail_misc.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    V2SetSkip::State& state = V2SetSkip::ThreadState();
    if ((pipeline.V2Stages() & (1u << stage_index)) == 0 ||
        stage_index >= V2SetSkip::MaxStages || !state.plan_reusable[stage_index]) {
        V2SetSkip::skip_bail_plan.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const V2SetSkip::StageMemo& memo = state.memo[stage_index];
    if (!memo.valid || !memo.reusable || memo.ctx != &ctx || memo.pipeline != &pipeline ||
        memo.serial + 1 != state.serial || memo.pgm != stage.pgm_hash) {
        V2SetSkip::skip_bail_serial.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (memo.lod_bias != u64(std::bit_cast<u32>(ctx.sampler_lod_bias)) ||
        memo.force_aniso != ForceAnisoWanted() ||
        memo.ta_bc != Regs().ta_bc_base.Address<VAddr>()) {
        V2SetSkip::skip_bail_misc.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const auto descriptors = pipeline.V2Descriptors(stage_index);
    if (descriptors.size() != memo.slots.size()) {
        V2SetSkip::skip_bail_shape.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const auto flat = stage.FlatUserData();
    for (u32 j = 0; j < descriptors.size(); ++j) {
        const auto& resource = descriptors[j];
        const V2SetSkip::SlotMemo& slot = memo.slots[j];
        if (resource.table_mask != 0 || resource.binding != slot.binding ||
            resource.dwords != slot.dwords || u8(ExpectedKind(resource.kind)) != slot.kind ||
            ExpectedKind(resource.kind) == V2SetSkip::SlotKind::Constants) {
            V2SetSkip::skip_bail_shape.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        std::array<u32, 8> words{};
        const bool readable = V2SetSkip::FlatWords(resource, flat, words);
        if (!readable || slot.readable == 0 ||
            std::memcmp(words.data(), slot.words.data(), resource.dwords * sizeof(u32)) != 0) {
            V2SetSkip::skip_bail_shape.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (resource.kind == ShaderV2::DescriptorKind::Sampler) {
            if (slot.sampler_valid == 0) {
                V2SetSkip::skip_bail_shape.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        } else if (resource.kind == ShaderV2::DescriptorKind::SampledImage) {
            if (slot.has_use == 0) {
                V2SetSkip::skip_bail_image.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            const V2SetSkip::ImageMemo& use = memo.images[slot.use];
            if (!use.valid) {
                // The words are unchanged, but a previously unmapped T# range can become mapped;
                // the full path would bind a real image then.
                if (use.address != 0 && memory->IsValidGpuMapping(use.address, 0)) {
                    V2SetSkip::skip_bail_image.fetch_add(1, std::memory_order_relaxed);
                    return false;
                }
            } else if (!V2SetSkip::ImageReusable(texture_cache, use)) {
                V2SetSkip::skip_bail_image.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        } else if (resource.kind == ShaderV2::DescriptorKind::StorageBuffer) {
            if (slot.has_use == 0) {
                continue; // a null V#: the words alone decide
            }
            const V2SetSkip::BufferMemo& use = memo.buffers[slot.use];
            if (use.ring != ~0u) {
                const RingBinding* ring =
                    use.buffer_index != ~0u ? FindRingBinding(stage, use.buffer_index) : nullptr;
                if (ring == nullptr && use.guest != 0) {
                    ring = FindRingBinding(stage, use.guest);
                }
                if (ring == nullptr || ring->ring != use.ring ||
                    ring->offset != use.ring_offset || ring->size != use.ring_size) {
                    V2SetSkip::skip_bail_buffer.fetch_add(1, std::memory_order_relaxed);
                    return false;
                }
            } else if (use.buffer != nullptr) {
                if (!use.reusable || scheduler.CurrentTick() != use.tick ||
                    BbMem::cpu_change_epoch.load(std::memory_order_acquire) != use.epoch ||
                    buffer_cache.BindingGeneration() != use.generation ||
                    buffer_cache.IsRegionGpuModified(use.guest, use.guest_size)) {
                    V2SetSkip::skip_bail_buffer.fetch_add(1, std::memory_order_relaxed);
                    return false;
                }
            } else if (use.ring == ~0u && use.guest != 0 && use.guest_size != 0) {
                // A readable V# that resolved to null (not resident, offset not passable) can
                // resolve to a real buffer on the next draw; replay must not keep the null.
                V2SetSkip::skip_bail_buffer.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }
    }
    V2SetSkip::skip_reused.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void Rasterizer::V2ReplayStage(DrawBindingContext& ctx, const Shader::Info& stage,
                               u32 stage_index, u32& write_index, bool& uses_dma) {
    V2SetSkip::State& state = V2SetSkip::ThreadState();
    V2SetSkip::StageMemo& memo = state.memo[stage_index];
    // The fresh context has no entries of this stage: re-append its flat record and every
    // descriptor, then replay the per-draw side effects. The expensive lookups (Resolve,
    // FindTexture, ObtainBuffer) stay saved; only the tiny infos/writes are copied.
    const auto flat = PrepareV2Flat(stage, stage_index);
    ctx.set_writes.reserve(ctx.set_writes.size() + 1 + memo.slots.size());
    ctx.set_writes.resize(ctx.set_writes.size() + 1 + memo.slots.size());
    ctx.buffer_infos.emplace_back(flat.buffer, flat.offset, flat.size);
    ctx.set_writes[write_index++] = vk::WriteDescriptorSet{
        .dstBinding = ShaderV2::UserDataBinding(stage_index),
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eStorageBuffer,
        .pBufferInfo = &ctx.buffer_infos.back(),
    };
    for (const V2SetSkip::SlotMemo& slot : memo.slots) {
        if (slot.kind == u8(V2SetSkip::SlotKind::Sampler)) {
            // Re-ask the cache: the sampler GC may have destroyed the handle the previous draw
            // put into this entry, and the lookup also stakes the LRU for this draw.
            Gcn::Sampler sharp = slot.sampler;
            const bool depth = slot.sampler_depth != 0;
            if (ForceAnisoWanted()) {
                ForceAnisotropy(sharp, depth);
            }
            const vk::Sampler sampler =
                texture_cache.GetSampler(sharp, Regs().ta_bc_base, depth, slot.sampler_lod);
            ctx.image_infos.emplace_back(sampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
            ctx.set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = slot.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eSampler,
                .pImageInfo = &ctx.image_infos.back(),
            };
            continue;
        }
        if (slot.kind == u8(V2SetSkip::SlotKind::Image)) {
            vk::DescriptorImageInfo info{};
            if (slot.has_use == 0) {
                info = vk::DescriptorImageInfo{VK_NULL_HANDLE, VK_NULL_HANDLE,
                                               vk::ImageLayout::eShaderReadOnlyOptimal};
            } else {
                const V2SetSkip::ImageMemo& use = memo.images[slot.use];
                info = use.info;
                if (use.valid) {
                    auto& image = texture_cache.GetImage(use.id);
                    image.binding.is_bound = 1u;
                    texture_cache.MarkFound(use.id);
                    ctx.bound_images.emplace_back(use.id);
                    const bool depth = image.info.props.is_depth;
                    bool barrier = false;
                    if ((image.binding.force_general || image.binding.is_target) && !depth) {
                        if (instance.IsAttachmentFeedbackLoopLayoutSupported() &&
                            image.binding.is_target) {
                            barrier = runtime.Transit(
                                &image, vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT,
                                vk::PipelineStageFlagBits2::eAllGraphics,
                                vk::AccessFlagBits2::eShaderRead);
                        } else {
                            barrier = runtime.Transit(&image, vk::ImageLayout::eGeneral,
                                                      vk::PipelineStageFlagBits2::eAllCommands,
                                                      vk::AccessFlagBits2::eShaderRead |
                                                          vk::AccessFlagBits2::eShaderWrite);
                        }
                    } else {
                        scene_targets->sampled_access = true;
                        barrier = runtime.Transit(
                            &image,
                            depth ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                  : vk::ImageLayout::eShaderReadOnlyOptimal,
                            vk::PipelineStageFlagBits2::eAllCommands,
                            vk::AccessFlagBits2::eShaderRead, use.range);
                        scene_targets->sampled_access = false;
                    }
                    ctx.needs_barrier |= barrier;
                    image.usage.texture |= 1u;
                    info.imageLayout = image.backing->state.layout;
                }
            }
            ctx.image_infos.emplace_back(info);
            ctx.set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = slot.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eSampledImage,
                .pImageInfo = &ctx.image_infos.back(),
            };
            continue;
        }
        if (slot.kind == u8(V2SetSkip::SlotKind::StorageBuffer)) {
            if (slot.has_use != 0) {
                const V2SetSkip::BufferMemo& use = memo.buffers[slot.use];
                if (use.ring == ~0u && use.buffer != nullptr && use.bound) {
                    ctx.bound_buffers.emplace_back(use.buffer, use.offset, use.guest_size, false,
                                                   use.guest);
                    if (InPlaceReads::Enabled()) {
                        InPlaceReads::Note(use.guest, use.guest_size, scheduler.CurrentTick(),
                                           stage.pgm_hash, 0);
                    }
                    ctx.needs_barrier |=
                        runtime.IsBufferAccessed(use.buffer, use.offset, use.guest_size, false) ||
                        runtime.PagedReadNeedsBarrier(use.guest, use.guest_size);
                }
                if (use.adjust != 0) {
                    ctx.push_data.AddOffset(use.offset_index, use.adjust);
                }
                ctx.buffer_infos.push_back(use.info);
            } else {
                ctx.buffer_infos.emplace_back(VK_NULL_HANDLE, 0, vk::DeviceSize(VK_WHOLE_SIZE));
            }
            ctx.set_writes[write_index++] = vk::WriteDescriptorSet{
                .dstBinding = slot.binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .pBufferInfo = &ctx.buffer_infos.back(),
            };
        }
    }
    ctx.set_writes.resize(write_index);
    uses_dma |= memo.uses_dma;
    memo.serial = state.serial; // the next draw may chain on this one
}

} // namespace Vulkan
