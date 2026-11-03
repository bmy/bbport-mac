// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport guest memory: the memory type a guest memory chunk lives in. One function for the
// startup probes and the chunk allocator: the probe must validate exactly what the chunks later
// take (the same type on the same GPU).
#pragma once

#include <cstdint>
#include <vulkan/vulkan_core.h>

namespace BbGuestMemory::detail {

/// Where the chosen type is: for the log (an integrated GPU's system memory is device-local).
enum class GuestTypeSource : std::uint8_t {
    None,
    Vram,              ///< DEVICE_LOCAL|HOST_VISIBLE (BB_GUEST_VRAM: through the PCI BAR)
    SystemCached,      ///< HOST_VISIBLE|HOST_CACHED, not DEVICE_LOCAL (discrete GPUs)
    IntegratedCached,  ///< DEVICE_LOCAL|HOST_VISIBLE|HOST_CACHED (an integrated GPU's RAM)
    IntegratedVisible, ///< DEVICE_LOCAL|HOST_VISIBLE (cached flag absent; measured at startup)
};

struct GuestType {
    std::uint32_t index = ~0u;
    GuestTypeSource source = GuestTypeSource::None;
};

namespace impl {
inline bool Allowed(VkMemoryPropertyFlags flags, bool uncached) {
    const bool is_uncached = (flags & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) != 0;
    return is_uncached == uncached;
}
inline VkMemoryPropertyFlags Flags(const VkPhysicalDeviceMemoryProperties& properties,
                                   std::uint32_t index) {
    return properties.memoryTypes[index].propertyFlags;
}
} // namespace impl

/// The type for a dma-buf/udmabuf chunk or an import whose memory type bits are `bits`.
/// `relaxed`: the GPU's system memory may be DEVICE_LOCAL (integrated GPUs: ANV's every type is
/// device-local, its RAM included), so a device-local host-visible cached type is taken too;
/// `uncached`: only VK_AMD_device_coherent_memory types (a diagnostic). On discrete GPUs the
/// preference is unchanged: HOST_VISIBLE|HOST_CACHED without DEVICE_LOCAL, else none.
/// `in_vram` (BB_GUEST_VRAM): host-visible device-local memory first, as before.
inline GuestType PickGuestMemoryType(const VkPhysicalDeviceMemoryProperties& properties,
                                     std::uint32_t bits, bool relaxed, bool uncached,
                                     bool in_vram = false, bool prefer_integrated = false) {
    constexpr VkMemoryPropertyFlags HostVisible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    constexpr VkMemoryPropertyFlags HostCached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    constexpr VkMemoryPropertyFlags DeviceLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto find = [&](VkMemoryPropertyFlags want, bool device_local, bool exclude_device_local,
                          bool check_uncached = true) {
        for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
            const auto flags = impl::Flags(properties, i);
            if (!(bits & (1u << i)) || (flags & want) != want) {
                continue;
            }
            if (exclude_device_local && (flags & DeviceLocal)) {
                continue;
            }
            if (device_local && !(flags & DeviceLocal)) {
                continue;
            }
            if (check_uncached && !impl::Allowed(flags, uncached)) {
                continue;
            }
            return i;
        }
        return ~0u;
    };
    if (in_vram) {
        // As before BB_GUEST_UNCACHED: the BAR type is the point of BB_GUEST_VRAM.
        if (const auto i = find(HostVisible | DeviceLocal, true, false, false); i != ~0u) {
            return {i, GuestTypeSource::Vram};
        }
    }
    // BB_GUEST_TYPE_DEVICE_LOCAL (tests on an APU whose driver also offers a non-device-local
    // host type): the integrated type first, as the startup check must validate that one.
    if (prefer_integrated && relaxed) {
        if (const auto i = find(HostVisible | HostCached | DeviceLocal, true, false); i != ~0u) {
            return {i, GuestTypeSource::IntegratedCached};
        }
        if (const auto i = find(HostVisible | DeviceLocal, true, false); i != ~0u) {
            return {i, GuestTypeSource::IntegratedVisible};
        }
    }
    // What every GPU used before: cached system memory that is not VRAM.
    if (const auto i = find(HostVisible | HostCached, false, true); i != ~0u) {
        return {i, GuestTypeSource::SystemCached};
    }
    if (!relaxed) {
        return {};
    }
    // An integrated GPU's RAM is DEVICE_LOCAL: ANV (Intel Iris Xe, UHD) has no other host memory.
    if (const auto i = find(HostVisible | HostCached | DeviceLocal, true, false); i != ~0u) {
        return {i, GuestTypeSource::IntegratedCached};
    }
    // Some integrated drivers do not set HOST_CACHED on their only host-visible type. The
    // startup probe measures the CPU's read speed through the dma-buf and refuses a slow one.
    if (const auto i = find(HostVisible | DeviceLocal, true, false); i != ~0u) {
        return {i, GuestTypeSource::IntegratedVisible};
    }
    return {};
}

/// The type for an import of host memory (a guest chunk through VK_EXT_external_memory_host): the
/// types that worked before first (host-visible, not DEVICE_LOCAL, cached ones first), then, when
/// `relaxed`, an integrated GPU's DEVICE_LOCAL host-visible type. ANV (Intel Iris Xe, Arc) has no
/// other host memory, and the import failed with "no host-visible type" there (#406). The second
/// pass is Wooloomooloo2's two-pass fallback: a discrete GPU's choice does not change.
inline std::uint32_t PickHostImportType(const VkPhysicalDeviceMemoryProperties& properties,
                                        std::uint32_t bits, bool relaxed, bool uncached) {
    constexpr VkMemoryPropertyFlags HostVisible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    constexpr VkMemoryPropertyFlags HostCached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    constexpr VkMemoryPropertyFlags DeviceLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto find = [&](bool cached, bool device_local) {
        for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
            const auto flags = impl::Flags(properties, i);
            if (!(bits & (1u << i)) || (flags & HostVisible) == 0 ||
                ((flags & DeviceLocal) != 0) != device_local ||
                (cached && (flags & HostCached) == 0) || !impl::Allowed(flags, uncached)) {
                continue;
            }
            return i;
        }
        return ~0u;
    };
    for (const bool cached : {true, false}) {
        if (const auto i = find(cached, false); i != ~0u) {
            return i;
        }
    }
    if (!relaxed) {
        return ~0u;
    }
    for (const bool cached : {true, false}) {
        if (const auto i = find(cached, true); i != ~0u) {
            return i;
        }
    }
    return ~0u;
}

} // namespace BbGuestMemory::detail
