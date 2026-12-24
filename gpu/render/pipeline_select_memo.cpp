// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the registers a pipeline selection reads, kept as a 128-bit key (pipeline_select_memo.h).
// Ported from bine (pipeline_select_memo.cpp, 2026-10-30).
#include "render/pipeline_select_memo.h"

#include <algorithm>
#include <bit>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <vector>

#include "shim/bbport_toggles.h"
#include <cstring>
#include <xxhash.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "shim/bb_env.h"

namespace Vulkan {

int RegsState::Mode() {
    static const int mode = [] {
        const char* env = bb_env("BB_PIPELINE_MEMO");
        return env && *env ? std::atoi(env) : 1;
    }();
    return mode;
}

RegsState::RegsState(const Gcn::Regs& regs)
    : blocks{std::make_unique<Key[]>(Gcn::RegDirty::NumBlocks)} {
    const auto ignore = [&](const auto& field) {
        const auto first = size_t(reinterpret_cast<const u8*>(&field) -
                                  reinterpret_cast<const u8*>(regs.reg_array.data())) / sizeof(u32);
        const size_t words = (sizeof(field) + sizeof(u32) - 1) / sizeof(u32);
        for (size_t w = first; w < first + words && w < ignored.size(); ++w) {
            ignored.set(w);
        }
    };
    // User data: the specialization check reads the resources it points to, and every stage's
    // info takes it anew (PipelineCache::TryRememberedSelection).
    for (const auto* program : {&regs.ps_program, &regs.vs_program, &regs.gs_program,
                                &regs.es_program, &regs.hs_program, &regs.ls_program}) {
        ignore(program->user_data);
    }
    // Compute: a graphics selection does not read it.
    ignore(regs.cs_program);
    // Dynamic state and draw parameters.
    ignore(regs.viewports);
    ignore(regs.viewport_scissors);
    ignore(regs.viewport_depths);
    ignore(regs.screen_scissor);
    ignore(regs.window_scissor);
    ignore(regs.generic_scissor);
    ignore(regs.blend_constants);
    ignore(regs.stencil_ref_front);
    ignore(regs.stencil_ref_back);
    ignore(regs.stencil_clear);
    ignore(regs.index_offset);
    ignore(regs.index_base_address);
    ignore(regs.index_size);
    ignore(regs.max_index_size);
    ignore(regs.num_indices);
    ignore(regs.num_instances);
    // Target addresses: selection only asks whether a target is bound (the formats decide the
    // rest). Render targets move every frame (a ring, double buffers): with their addresses in the
    // key a frame found few of its states again.
    const auto flag = [&](const auto& field) {
        const auto word = size_t(reinterpret_cast<const u8*>(&field) -
                                 reinterpret_cast<const u8*>(regs.reg_array.data())) / sizeof(u32);
        as_flag.set(word);
    };
    for (const auto& cb : regs.color_buffers) {
        flag(cb.base_address);
        flag(cb.cmask_base_address);
        flag(cb.fmask_base_address);
        ignore(cb.clear_word0);
        ignore(cb.clear_word1);
    }
    flag(regs.depth_buffer.z_read_base);
    flag(regs.depth_buffer.stencil_read_base);
    flag(regs.depth_buffer.z_write_base);
    flag(regs.depth_buffer.stencil_write_base);
    flag(regs.depth_htile_data_base);
    // The hull stage's configuration counts only with that stage enabled (games leave another
    // draw's patch counts there: Bloodborne's states differed in nothing else from frame to frame).
    const auto word_of = [&](const auto& field) {
        return size_t(reinterpret_cast<const u8*>(&field) -
                      reinterpret_cast<const u8*>(regs.reg_array.data())) / sizeof(u32);
    };
    stage_enable_word = word_of(regs.stage_enable);
    ls_hs_config_word = word_of(regs.ls_hs_config);
    hashed = std::make_unique<u32[]>(Gcn::Regs::NumRegs);
    ignore_masks = std::make_unique<u32[]>(Gcn::RegDirty::NumBlocks);
    flag_masks = std::make_unique<u32[]>(Gcn::RegDirty::NumBlocks);
    for (size_t w = 0; w < Gcn::Regs::NumRegs; ++w) {
        const u32 bit = 1u << (w % Gcn::RegDirty::BlockWords);
        ignore_masks[w / Gcn::RegDirty::BlockWords] |= ignored.test(w) ? bit : 0;
        flag_masks[w / Gcn::RegDirty::BlockWords] |= as_flag.test(w) ? bit : 0;
    }
}

void RegsState::Accumulate(const Gcn::RegDirty& dirty) {
    changed |= dirty.blocks;
    reset_seen |= dirty.reset;
}

RegsState::Key RegsState::BlockKey(const Gcn::Regs& regs, size_t block) const {
    const size_t first = block * Gcn::RegDirty::BlockWords;
    static_assert(Gcn::RegDirty::BlockWords == 32);
    std::array<u32, Gcn::RegDirty::BlockWords> words;
    std::memcpy(words.data(), regs.reg_array.data() + first, sizeof(words));
    if (const u32 ignore = ignore_masks[block], flag = flag_masks[block]; ignore | flag) {
        for (u32 w = 0; w < 32; ++w) {
            const u32 bit = 1u << w;
            words[w] = (ignore & bit) ? 0u : (flag & bit) ? u32(words[w] != 0) : words[w];
        }
    }
    if (ls_hs_config_word / Gcn::RegDirty::BlockWords == block &&
        !std::bit_cast<Gcn::ShaderStageEnable>(regs.reg_array[stage_enable_word]).hs_en) {
        words[ls_hs_config_word - first] = 0;
    }
    const XXH128_hash_t hash = XXH3_128bits_withSeed(words.data(), sizeof(words), block + 1);
    return {hash.low64, hash.high64};
}

namespace {
/// Bit w set: word w of the two 32-word blocks differs.
u32 DifferingWords(const u32* a, const u32* b) {
#if defined(__SSE2__)
    u32 same = 0;
    for (u32 i = 0; i < 8; ++i) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i * 4));
        const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i * 4));
        same |= u32(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(x, y)))) << (i * 4);
    }
    return ~same;
#else
    u32 differ = 0;
    for (u32 w = 0; w < 32; ++w) {
        differ |= u32(a[w] != b[w]) << w;
    }
    return differ;
#endif
}

/// BB_PIPELINE_MEMO_WHY=1 (diagnostics): the register words selection reads that change most
/// often between draws, every 2^16 updates.
struct WhyStats {
    std::unique_ptr<u32[]> last = std::make_unique<u32[]>(Gcn::Regs::NumRegs);
    std::unique_ptr<u32[]> counts = std::make_unique<u32[]>(Gcn::Regs::NumRegs);
    u64 updates = 0;
};
} // namespace

RegsState::Key RegsState::Update(const Gcn::Regs& regs, const Gcn::RegDirty& pending) {
    static const bool why = bb_env_on("BB_PIPELINE_MEMO_WHY");
    static WhyStats stats;
    if (why) {
        for (size_t w = 0; w < Gcn::Regs::NumRegs; ++w) {
            if (!ignored.test(w) && !as_flag.test(w) && regs.reg_array[w] != stats.last[w]) {
                ++stats.counts[w];
                stats.last[w] = regs.reg_array[w];
            }
        }
        if ((++stats.updates & 0xFFFF) == 0) {
            std::vector<std::pair<u32, u32>> top;
            for (u32 w = 0; w < Gcn::Regs::NumRegs; ++w) {
                if (stats.counts[w]) {
                    top.emplace_back(stats.counts[w], w);
                }
            }
            std::sort(top.rbegin(), top.rend());
            std::printf("Pipeline memo why (%llu updates):", (unsigned long long)stats.updates);
            for (size_t i = 0; i < std::min<size_t>(24, top.size()); ++i) {
                std::printf(" %#x:%u", top[i].second, top[i].first);
            }
            std::printf("\n");
            std::fill_n(stats.counts.get(), Gcn::Regs::NumRegs, 0u);
        }
    }
    const auto apply = [&](size_t block) {
        ++blocks_seen;
        u32* last = hashed.get() + block * Gcn::RegDirty::BlockWords;
        const u32* now_words = regs.reg_array.data() + block * Gcn::RegDirty::BlockWords;
        if (valid) {
            // Rewritten with the same words where selection looks (user data changes every draw).
            if ((DifferingWords(now_words, last) & ~ignore_masks[block]) == 0) {
                return;
            }
        }
        std::memcpy(last, now_words, Gcn::RegDirty::BlockWords * sizeof(u32));
        ++blocks_hashed;
        const Key now = BlockKey(regs, block);
        sum.low += now.low - blocks[block].low;
        sum.high += now.high - blocks[block].high;
        blocks[block] = now;
    };
    if (!valid) {
        sum = {};
        for (size_t block = 0; block < Gcn::RegDirty::NumBlocks; ++block) {
            blocks[block] = {};
            apply(block);
        }
        valid = true;
    } else if (pending.reset || reset_seen) {
        // CLEAR_STATE: any block may have changed; the unchanged ones are skipped by their words.
        ++resets;
        for (size_t block = 0; block < Gcn::RegDirty::NumBlocks; ++block) {
            apply(block);
        }
    } else {
        const auto all = changed | pending.blocks;
#if defined(__GLIBCXX__)
        for (size_t block = all._Find_first(); block < all.size(); block = all._Find_next(block)) {
            apply(block);
        }
#else
        for (size_t block = 0; block < all.size(); ++block) {
            if (all.test(block)) {
                apply(block);
            }
        }
#endif
    }
    changed.reset();
    reset_seen = false;
    if (why && (stats.updates & 63) == 0) {
        // The incremental key against a full one: blocks written without a dirty mark.
        Key full{};
        u32 stale = 0, first_stale = ~0u;
        for (size_t block = 0; block < Gcn::RegDirty::NumBlocks; ++block) {
            const Key k = BlockKey(regs, block);
            full.low += k.low;
            full.high += k.high;
            if (!(k == blocks[block])) {
                ++stale;
                first_stale = std::min<u32>(first_stale, u32(block));
                blocks[block] = k;
            }
        }
        if (stale) {
            static u32 told = 0;
            if (told++ < 20) {
                std::printf("Pipeline memo why: %u blocks changed without a mark (first %#x)\n",
                            stale, first_stale * Gcn::RegDirty::BlockWords);
            }
            sum = full;
        }
        // Blocks whose content the previous frame never had.
        static std::unordered_set<u64> seen_now, seen_before;
        static u64 frame = 0;
        static std::vector<u32> novel(Gcn::RegDirty::NumBlocks);
        const u64 now_frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
        if (now_frame != frame) {
            frame = now_frame;
            seen_before.swap(seen_now);
            seen_now.clear();
            if ((frame % 120) == 0) {
                std::vector<std::pair<u32, u32>> top;
                for (u32 b = 0; b < novel.size(); ++b) {
                    if (novel[b]) top.emplace_back(novel[b], b);
                }
                std::sort(top.rbegin(), top.rend());
                std::printf("Pipeline memo why: blocks new to the frame:");
                for (size_t i = 0; i < std::min<size_t>(12, top.size()); ++i) {
                    std::printf(" %#x:%u", top[i].second * Gcn::RegDirty::BlockWords, top[i].first);
                }
                std::printf("\n");
                std::fill(novel.begin(), novel.end(), 0u);
            }
        }
        for (size_t block = 0; block < Gcn::RegDirty::NumBlocks; ++block) {
            const u64 tag = blocks[block].low ^ (u64(block) << 50);
            seen_now.insert(tag);
            if (!seen_before.empty() && !seen_before.contains(tag)) {
                ++novel[block];
            }
        }
    }
    return sum;
}

} // namespace Vulkan
