// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport shader backend: the next free binding slots while the stages of a pipeline are laid
// out one after the other.
#pragma once

#include "common/types.h"
#include "shader/resource.h"

namespace Shader::Backend {

struct Bindings {
    u32 unified{};   ///< descriptor binding index (all kinds)
    u32 buffer{};    ///< buffer index (push data offsets)
    u32 user_data{}; ///< user data register slot in the push data

    auto operator<=>(const Bindings&) const = default;
};

/// A push data counter with this bit hands out slots from its value downwards.
inline constexpr u32 CountDown = 0x80000000u;

/// The `i`-th slot after `counter` (in its direction).
[[nodiscard]] inline u32 SlotAt(u32 counter, u32 i) {
    return (counter & CountDown) ? (counter & ~CountDown) - i : counter + i;
}
/// Hands out the next slot of `counter`.
inline u32 TakeSlot(u32& counter) {
    const u32 slot = SlotAt(counter, 0);
    counter = (counter & CountDown) ? CountDown | (slot - 1) : counter + 1;
    return slot;
}
/// Skips `n` slots of `counter`.
inline void SkipSlots(u32& counter, u32 n) {
    counter = (counter & CountDown) ? CountDown | ((counter & ~CountDown) - n) : counter + n;
}

/// bbport: a vertex stage starts at the same places whatever the stages before it bound (the
/// pixel shader, tessellation): descriptors from VertexUnifiedBase, buffer offset and user data
/// slots from the top of the push data down. One translation then serves every pixel shader it
/// is paired with (shadPS4 laid stages out one after the other: 20-55 % of the permutations of
/// three games differed in that alone). The pixel shader and the others still count up from 0:
/// they meet the vertex stage's slots only where the push data was full before too.
inline constexpr u32 VertexUnifiedBase = 192;
[[nodiscard]] inline Bindings VertexStart() {
    return {VertexUnifiedBase, CountDown | (NUM_BUFFERS - 1), CountDown | (NUM_USER_DATA_REGS - 1)};
}

/// Where a stage's bindings start: the vertex stage at VertexStart(), the others after `next`.
[[nodiscard]] inline Bindings StageStart(bool vertex, const Bindings& next) {
    return vertex ? VertexStart() : next;
}

} // namespace Shader::Backend
