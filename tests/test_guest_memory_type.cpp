// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The guest memory type choice (integrated GPUs: DEVICE_LOCAL host memory) and the mirror budget.
#include <cstdio>
#include <initializer_list>

#include "buffers/vram_budget.h"
#include "shim/bbport_guest_memory_type.h"

using BbGuestMemory::detail::GuestType;
using BbGuestMemory::detail::GuestTypeSource;
using BbGuestMemory::detail::PickGuestMemoryType;

namespace {

int failures = 0;
void Check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

VkPhysicalDeviceMemoryProperties Props(std::initializer_list<VkMemoryPropertyFlags> types) {
    VkPhysicalDeviceMemoryProperties props{};
    props.memoryTypeCount = static_cast<uint32_t>(types.size());
    uint32_t i = 0;
    for (const auto flags : types) {
        props.memoryTypes[i].propertyFlags = flags;
        props.memoryTypes[i].heapIndex = 0;
        ++i;
    }
    props.memoryHeapCount = 1;
    return props;
}

std::uint32_t HostType(const VkPhysicalDeviceMemoryProperties& props, std::uint32_t bits,
                       bool relaxed, bool uncached) {
    return BbGuestMemory::detail::PickHostImportType(props, bits, relaxed, uncached);
}

} // namespace

int main() {
    constexpr VkMemoryPropertyFlags Local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags Visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    constexpr VkMemoryPropertyFlags Cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    constexpr VkMemoryPropertyFlags Coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    // A discrete GPU: the cached system type, not VRAM.
    {
        const auto props = Props({Local, Visible | Cached | Coherent});
        const GuestType t = PickGuestMemoryType(props, 0x3, false, false);
        Check(t.index == 1 && t.source == GuestTypeSource::SystemCached, "discrete: system type");
    }
    // Intel (ANV): every type device-local; integrated takes the cached host type.
    {
        const auto props = Props({Local, Local | Visible | Coherent | Cached});
        Check(PickGuestMemoryType(props, 0x3, false, false).index == ~0u,
              "integrated type is not taken unless relaxed");
        const GuestType t = PickGuestMemoryType(props, 0x3, true, false);
        Check(t.index == 1 && t.source == GuestTypeSource::IntegratedCached,
              "integrated: device-local cached type");
    }
    // A type without HOST_CACHED is taken last (the startup probe measures the CPU speed).
    {
        const auto props = Props({Local, Local | Visible | Coherent});
        const GuestType t = PickGuestMemoryType(props, 0x3, true, false);
        Check(t.index == 1 && t.source == GuestTypeSource::IntegratedVisible,
              "integrated: visible type without cached flag");
    }
    // No allowed type: unchanged.
    {
        const auto props = Props({Local});
        Check(PickGuestMemoryType(props, 0x1, true, false).index == ~0u,
              "no host-visible type at all");
    }
    // BB_GUEST_TYPE_DEVICE_LOCAL: the device-local type first even when a system one exists.
    {
        const auto props = Props({Visible | Cached | Coherent,
                                  Local | Visible | Cached | Coherent});
        Check(PickGuestMemoryType(props, 0x3, true, false).index == 0,
              "default: the non-device-local type first");
        const GuestType t = PickGuestMemoryType(props, 0x3, true, false, false, true);
        Check(t.index == 1 && t.source == GuestTypeSource::IntegratedCached,
              "forced: the device-local type first");
    }
    // BB_GUEST_VRAM: the BAR type first.
    {
        const auto props = Props({Visible | Cached | Coherent,
                                  Local | Visible | Cached | Coherent});
        const GuestType t = PickGuestMemoryType(props, 0x3, false, false, true);
        Check(t.index == 1 && t.source == GuestTypeSource::Vram, "BB_GUEST_VRAM: BAR type first");
        // The BAR path does not apply BB_GUEST_UNCACHED (as before).
        const GuestType uncached_vram = PickGuestMemoryType(props, 0x3, false, true, true);
        Check(uncached_vram.index == 1, "BB_GUEST_VRAM ignores the uncached filter");
    }
    // BB_GUEST_UNCACHED: only the device-uncached type.
    {
        const auto props = Props({Visible | Cached | Coherent,
                                  Visible | Cached | Coherent | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD});
        const GuestType t = PickGuestMemoryType(props, 0x3, false, true);
        Check(t.index == 1, "uncached: only the coherent type");
    }
    // The forced switch is ignored while not relaxed.
    {
        const auto props = Props({Visible | Cached | Coherent,
                                  Local | Visible | Cached | Coherent});
        const GuestType t = PickGuestMemoryType(props, 0x3, false, false, false, true);
        Check(t.index == 0, "prefer with relaxed=false: the system type");
    }

    // Host-pointer imports (#406): the old choice first (host-visible, not DEVICE_LOCAL); an
    // integrated GPU's only DEVICE_LOCAL host-visible type is the fallback, and only when relaxed.
    {
        const auto props = Props({Local, Visible | Cached | Coherent});
        Check(HostType(props, 0x3, false, false) == 1, "host import: the system type");
        Check(HostType(props, 0x3, true, false) == 1, "host import: the system type first");
    }
    {
        const auto props = Props({Local, Local | Visible | Coherent | Cached});
        Check(HostType(props, 0x3, false, false) == ~0u,
              "host import: device-local refused unless relaxed");
        Check(HostType(props, 0x3, true, false) == 1,
              "host import: the integrated GPU's device-local type");
    }
    {
        const auto props = Props({Visible | Coherent, Visible | Cached | Coherent,
                                  Local | Visible | Cached | Coherent});
        Check(HostType(props, 0x7, true, false) == 1,
              "host import: a non-device-local cached type first");
        Check(HostType(props, 0x5, true, false) == 0,
              "host import: a non-cached system type before device-local");
        Check(HostType(props, 0x4, false, false) == ~0u,
              "host import: only a device-local type, not relaxed");
        Check(HostType(props, 0x4, true, false) == 2,
              "host import: only a device-local type, relaxed");
    }
    {
        // BB_GUEST_UNCACHED: only AMD's device-uncached type, as for the chunk type.
        const auto props = Props({Visible | Cached | Coherent,
                                  Visible | Coherent | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD});
        Check(HostType(props, 0x3, false, true) == 1, "host import: only the uncached type");
        Check(HostType(props, 0x3, false, false) == 0, "host import: cached when not uncached");
    }

    // Mirror budget: no percentage cap by default on any card; BB_MIRROR_ALLOC_PERCENT opts in.
    Check(VideoCore::VramBudget::MirrorAllocPercent(4ull << 30, -1) == 0, "small card no cap");
    Check(VideoCore::VramBudget::MirrorAllocPercent((4ull << 30) + 1, -1) == 0,
          "just above 4 GB: no cap");
    Check(VideoCore::VramBudget::MirrorAllocPercent(8ull << 30, -1) == 0, "large card no cap");
    Check(VideoCore::VramBudget::MirrorAllocPercent(4ull << 30, 0) == 0, "BB_MIRROR_ALLOC_PERCENT=0");
    Check(VideoCore::VramBudget::MirrorAllocPercent(4ull << 30, 75) == 75, "forced percent");
    Check(VideoCore::VramBudget::MirrorAllocPercent(4ull << 30, 90) == 90, "forced 90 %");
    Check(VideoCore::VramBudget::MirrorFits(3000, 100, 4096, 90), "fits under 90 %");
    Check(!VideoCore::VramBudget::MirrorFits(3600, 200, 4096, 90), "does not fit over 90 %");
    Check(VideoCore::VramBudget::MirrorFits(9999, 1, 4096, 0), "no cap");
    Check(VideoCore::VramBudget::MirrorFits(9999, 1, 0, 90), "no driver budget");

    // The largest mirror one allocation may grow to: 1/16 of the card, 128 MiB..2 GiB; forced
    // in MiB, 0 = no cap.
    Check(VideoCore::VramBudget::MirrorMaxBytes(8ull << 30, -1) == (512ull << 20), "8 GB: 512 MiB");
    Check(VideoCore::VramBudget::MirrorMaxBytes(4ull << 30, -1) == (256ull << 20), "4 GB: 256 MiB");
    Check(VideoCore::VramBudget::MirrorMaxBytes(2ull << 30, -1) == (128ull << 20), "2 GB: floor");
    Check(VideoCore::VramBudget::MirrorMaxBytes(32ull << 30, -1) == (2048ull << 20), "32 GB: ceiling");
    Check(VideoCore::VramBudget::MirrorMaxBytes(8ull << 30, 0) == 0, "forced: no cap");
    Check(VideoCore::VramBudget::MirrorMaxBytes(8ull << 30, 768) == (768ull << 20), "forced: 768 MiB");
    Check(VideoCore::VramBudget::MirrorMaxBytes(0, -1) == 0, "unknown budget: no cap");
    // Growth is capped, but a run already past the cap stays whole (splitting it is not done).
    Check(VideoCore::VramBudget::MirrorGrowthCap(0, 400, 576, 512) == 512, "growth capped");
    Check(VideoCore::VramBudget::MirrorGrowthCap(0, 400, 450, 512) == 450, "small growth kept");
    Check(VideoCore::VramBudget::MirrorGrowthCap(0, 600, 700, 512) == 600, "run past the cap whole");
    Check(VideoCore::VramBudget::MirrorGrowthCap(0, 400, 576, 0) == 576, "no cap");
    Check(VideoCore::VramBudget::MirrorGrowthCap(1000, 1400, 1600, 512) == 1512,
          "cap measured from the mirror start");
    Check(VideoCore::VramBudget::MirrorGrowthCap(1000, 1600, 1700, 512) == 1600,
          "base past the cap: no split here");

    // A promotion that found no room waits: the wait doubles per failure and resets on success.
    {
        VideoCore::VramBudget::MirrorRetry retry;
        Check(!retry.Blocked(0), "retry: free at first");
        retry.Failed(100, 30, 300);
        Check(retry.Blocked(100) && retry.Blocked(129) && !retry.Blocked(130), "retry: 30 frames");
        retry.Failed(130, 30, 300);
        Check(retry.Blocked(189) && !retry.Blocked(190), "retry: doubles to 60");
        retry.Failed(190, 30, 300);
        retry.Failed(310, 30, 300);
        retry.Failed(550, 30, 300);
        Check(retry.Blocked(849) && !retry.Blocked(850), "retry: capped at 300 frames");
        retry.Succeeded();
        Check(!retry.Blocked(850), "retry: success resets");
        retry.Failed(850, 30, 300);
        Check(retry.Blocked(850) && !retry.Blocked(880), "retry: base after reset");
    }

    if (failures == 0) {
        std::printf("guest-memory-type-test: ok\n");
    }
    return failures == 0 ? 0 : 1;
}
