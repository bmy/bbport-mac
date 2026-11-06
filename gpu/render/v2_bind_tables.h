// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, render slice: descriptor words that live in constant tables in guest
// memory. The plan calls a V#/T#/S# reached through an S_LOAD from a user-data pointer a "table"
// descriptor; the old path's SRT walker copied those words into the flattened user data at draw
// time. This binder reads them from guest memory at bind time, so a v2 module can use the same
// Plan slot it uses for a descriptor held directly in the user data.
#pragma once

#include <array>
#include <span>

#include "common/types.h"
#include "render/shader_v2.h"

namespace Vulkan::V2BindTables {

/// The dwords of one v2 descriptor: immediate bits and flattened-user-data words as usual, and
/// table words read through the 64-bit pointer in the user data (the SRT walker's read). False
/// when a word cannot be read (the caller binds an empty descriptor then, as a faulting walker
/// load supplies zero in the old path).
[[nodiscard]] bool Resolve(const ShaderV2::DescriptorBinding& binding, std::span<const u32> flat,
                           std::array<u32, 8>& dwords);

/// Copies a guest table range into `out` (bytes/4 words) at bind time, supplying zero for a word
/// whose address is not mapped. The old path's SRT walker copies the same values into the flat
/// buffer at draw time; binding the live range instead would let the GPU read words the game
/// rewrites for later draws.
void Snapshot(VAddr address, u32 bytes, std::span<u32> out);

} // namespace Vulkan::V2BindTables
