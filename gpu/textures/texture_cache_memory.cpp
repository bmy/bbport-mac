// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The texture cache: write-backs of GPU-written images and the collector that evicts images
// and samplers when memory runs short.
#include "textures/texture_cache.h"
#include "shim/bb_env.h"
#include "textures/image_spares.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <xxhash.h>

#include "bbport_free_check.h"
#include "bbport_guest_memory.h"
#include "common/scope_exit.h"
#include "core/memory.h"
#include "buffers/buffer_cache.h"
#include "vulkan/instance.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#ifdef __APPLE__
#include <dispatch/dispatch.h>

#include "platform/macos/memory_macos.h"
#endif

namespace VideoCore {

namespace {

constexpr u64 MiB = 1ull << 20;
constexpr u64 GiB = 1ull << 30;
/// Without a budget from the driver.
constexpr u64 DefaultPressureMemory = GiB + 512 * MiB;
constexpr u64 DefaultCriticalMemory = 3 * GiB;
/// The usage the marks are placed under (cards with more memory keep the rest for it).
constexpr s64 TargetThreshold = 8 * GiB;

u64 SteadySeconds() {
    return u64(std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count());
}

#ifdef __APPLE__
/// bbport (macOS): macOS's memory pressure (BbMacMemory::WatchPressure), polled by the collector:
/// textures go sooner for 30 s (NoteVramShort), and the marks are lower meanwhile (percent of
/// the budget: 85 after a warning, 70 after a critical notice).
u64 pressure_until = 0; ///< steady seconds
u64 pressure_percent = 100;

void PollMemoryPressure() {
    BbMacMemory::WatchPressure();
    const unsigned long events = BbMacMemory::TakePressure();
    if (events == 0) {
        // macOS notifies changes only: a warning still in force when the 30 s end keeps them
        // going (checked once then, not at every tick).
        if (pressure_until != 0 && SteadySeconds() >= pressure_until) {
            if (BbMacMemory::ReadSystem().pressure_level >= 2) {
                pressure_until = SteadySeconds() + 30;
                TextureCache::NoteVramShort();
            } else {
                pressure_until = 0;
            }
        }
        return;
    }
    const bool critical = (events & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0;
    const u64 now = SteadySeconds();
    // A critical notice is not undone by a warning within the 30 s.
    pressure_percent = now < pressure_until ? std::min<u64>(pressure_percent, critical ? 70 : 85)
                                            : (critical ? 70 : 85);
    pressure_until = now + 30;
    TextureCache::NoteVramShort();
    std::printf("Memory: macOS reports %s memory pressure: textures go sooner for 30 s, "
                "texture collector marks at %llu%% (BB_MEM_PRESSURE=0: off)\n",
                critical ? "critical" : "warning", (unsigned long long)pressure_percent);
}
#endif

} // namespace

void TextureCache::UpdateMemoryBudget(u64 budget) {
    if (!instance.CanReportMemoryUsage()) {
        trigger_gc_memory = 0;
        pressure_gc_memory = DefaultPressureMemory;
        critical_gc_memory = DefaultCriticalMemory;
        return;
    }
    const s64 local = s64(budget != 0 ? budget : instance.GetTotalMemoryBudget());
    const s64 threshold = std::min<s64>(local, TargetThreshold);
    // Pressure: 60 % of the threshold free, but on cards under 16 GB 30 % of the budget (at least
    // 2 GB): 60 % of an 8 GB card's budget had the collector evicting hundreds of images every
    // 5 s at 3 GB used (#204). Critical: 20 % of the threshold (at least 512 MB).
    const s64 pressure_free = std::min(threshold * 6 / 10, std::max(local * 3 / 10, s64(2 * GiB)));
    pressure_gc_memory = std::max<u64>(
        std::min(local - pressure_free, local - s64(GiB)), DefaultPressureMemory);
    critical_gc_memory = std::max<u64>(
        std::min(local - threshold * 2 / 10, local - s64(512 * MiB)), DefaultCriticalMemory);
    // Small cards: the floors above (1.5 and 3 GB) are past a 2 GB card's whole budget, so the
    // collector never turned aggressive and the driver paged VRAM out (GTX 1050 laptop: 1926 MiB
    // used of 1977, "critical 3072"). The marks stay under 80 % and 90 % of the budget (which
    // already leaves the system an eighth of the driver's): 70 % and 85 % held a 2 GB card at
    // ~1.1 GB with its textures evicted all the time. BB_GC_SMALL_MARKS=P,C (percent).
    static const std::pair<u64, u64> caps = [] {
        unsigned long long p = 80, c = 90;
        if (const char* v = bb_env("BB_GC_SMALL_MARKS")) {
            std::sscanf(v, "%llu,%llu", &p, &c);
        }
        return std::pair<u64, u64>{std::min<u64>(p, 95), std::min<u64>(c, 97)};
    }();
    pressure_gc_memory = std::min<u64>(pressure_gc_memory, u64(local) / 100 * caps.first);
    critical_gc_memory = std::min<u64>(critical_gc_memory, u64(local) / 100 * caps.second);
    // The collector runs at any usage: below the pressure mark it only evicts images unused for
    // BB_GC_IDLE_SECONDS (an area left behind). It used to start at (budget - 8 GB) / 2 (4 GB on
    // a 16 GB card): such images stayed. BB_GC_TRIGGER_MB=N: from N MiB on, as a test.
    static const u64 trigger_override = bb_env_int("BB_GC_TRIGGER_MB", ~0ull);
    trigger_gc_memory = trigger_override != ~0ull ? trigger_override << 20 : 0;
}

void TextureCache::ProcessDownloadImages() {
    // Every fence comes here (~450 a frame): the lock only when something is queued.
    if (!downloads_queued.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock lk{download_mutex};
    downloads_queued.store(false, std::memory_order_relaxed);
    for (const ImageId image_id : download_images) {
        DownloadImageMemory(image_id, true);
    }
    download_images.clear();
}

void TextureCache::DownloadImageMemory(ImageId image_id, bool sync) {
    Image& image = slot_images[image_id];
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        return;
    }
    const ImageInfo& info = image.info;
    const u32 bytes =
        info.pitch * info.size.height * info.size.depth * info.resources.layers * (info.num_bits / 8);
    ASSERT(bytes <= info.guest_size);
    // A linear image's smaller levels too, where its own layout puts them (as uploads read
    // them): written back with level 0 alone, levels the GPU wrote came back stale after an
    // eviction.
    const u32 levels = !info.IsTiled() && info.skip_levels == 0 ? info.resources.levels : 1u;
    u32 bytes_all = bytes;
    for (u32 level = 1; level < levels; ++level) {
        const auto& layout = info.mips_layout[level];
        bytes_all = std::max(bytes_all, layout.offset + layout.size);
    }
    ASSERT(bytes_all <= info.guest_size);
    const auto copies_to = [&](vk::DeviceSize offset) {
        const auto aspect =
            info.props.is_depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor;
        boost::container::small_vector<vk::BufferImageCopy, 14> copies;
        copies.push_back({
            .bufferOffset = offset,
            .bufferRowLength = info.pitch,
            .bufferImageHeight = info.size.height,
            .imageSubresource{
                .aspectMask = aspect,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = info.resources.layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {info.size.width, info.size.height, info.size.depth},
        });
        for (u32 level = 1; level < levels; ++level) {
            const auto& layout = info.mips_layout[level];
            if (layout.size == 0) {
                break;
            }
            const u32 width = std::max(info.size.width >> level, 1u);
            const u32 height = std::max(info.size.height >> level, 1u);
            const u32 depth = info.props.is_volume ? std::max(info.size.depth >> level, 1u) : 1u;
            copies.push_back({
                .bufferOffset = offset + layout.offset,
                .bufferRowLength = layout.pitch,
                .bufferImageHeight = layout.height,
                .imageSubresource{
                    .aspectMask = aspect,
                    .mipLevel = level,
                    .baseArrayLayer = 0,
                    .layerCount = info.resources.layers,
                },
                .imageOffset = {0, 0, 0},
                .imageExtent = {layout.pitch ? std::min(layout.pitch, width) : width,
                                layout.height ? std::min(layout.height, height) : height, depth},
            });
        }
        return copies;
    };

    // The game's memory in place: the GPU copies the image there itself, in stream order (before
    // the fences that follow). Where the memory has a VRAM copy it copies into that too, so
    // buffers bound over it read the image's data in order (issue #122: motion blur read a render
    // target as a buffer from a copy refreshed only once the CPU write-back landed, frames later).
    if (info.guest_address != 0) {
        const auto [arena, offset] = buffer_cache.ObtainBuffer(info.guest_address, bytes_all, true);
        const auto copies = copies_to(offset);
        runtime.DownloadImage(&image, arena, copies);
        if (buffer_cache.IsInPlace(info.guest_address, bytes_all)) {
            return;
        }
    }
    const auto staging =
        runtime.GetStagingPool().Request(bytes_all, MemoryType::HostCached, 16, !sync);
    const auto copies = copies_to(staging.offset);
    runtime.DownloadImage(&image, staging.buffer, copies);
    // Each level's own bytes: what lies between levels is not the image's.
    boost::container::small_vector<std::pair<u32, u32>, 14> ranges{{0u, bytes}};
    for (std::size_t i = 1; i < copies.size(); ++i) {
        const auto& layout = info.mips_layout[copies[i].imageSubresource.mipLevel];
        ranges.emplace_back(layout.offset, layout.size);
    }
    const auto write_back = [this, address = info.guest_address, ranges](const auto& download) {
        download.Invalidate();
        for (const auto [offset, size] : ranges) {
            BbFreeCheck::Check(address + offset, size, download.mapped + offset,
                               BbFreeCheck::ImageDownload);
            Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(address + offset),
                                                      download.mapped + offset, size);
            buffer_cache.InvalidateMemory(address + offset, size);
        }
    };
    if (sync) {
        scheduler.Finish();
        write_back(staging);
    } else {
        scheduler.DeferPriorityOperation([this, staging, write_back] {
            write_back(staging);
            runtime.GetStagingPool().FreeDeferred(staging);
        });
    }
}

bool TextureCache::KeepsGpuData(const Image& image, bool compare) {
    if (image.SafeToDownload()) {
        return true;
    }
    // Only a page it shares was written (MaybeCpuDirty alone): its bytes unchanged since then
    // mean the GPU's data is still the newest. Freed unsaved, a render target lost its contents
    // whenever the game wrote next to it. Without `compare` such an image counts as holding
    // GPU data (kept, not hashed on every pass). The flag stays: its pages are not watched.
    if (False(image.flags & ImageFlagBits::GpuModified) ||
        (image.flags & ImageFlagBits::Dirty) != ImageFlagBits::MaybeCpuDirty) {
        return false;
    }
    return !compare ||
           XXH3_64bits(std::bit_cast<const u8*>(image.info.guest_address),
                       image.info.guest_size) == image.maybe_dirty_hash;
}

void TextureCache::NoteVramShort() {
    vram_short_until.store(SteadySeconds() + 30, std::memory_order_relaxed);
}

bool TextureCache::VramShort() {
    return SteadySeconds() < vram_short_until.load(std::memory_order_relaxed);
}

void TextureCache::RunGarbageCollector() {
    SCOPE_EXIT {
        ++gc_tick;
    };
    GarbageCollectImages();
    GarbageCollectSamplers();
}

void TextureCache::GarbageCollectImages() {
    if (instance.CanReportMemoryUsage()) {
        total_used_memory = instance.GetDeviceMemoryUsage();
        // Integrated GPUs (Steam Deck): the usage covers system memory heaps holding much more
        // than images, over the startup budget: the marks follow the driver's current budget.
        // BB_GC_BUDGET_MB=N: so on any GPU with a fixed budget (tests).
        static const u64 forced_budget = bb_env_int("BB_GC_BUDGET_MB", 0) << 20;
        if (instance.IsIntegrated() || forced_budget) {
            u64 budget = forced_budget ? forced_budget : instance.GetDeviceMemoryBudgetNow();
#ifdef __APPLE__
            // bbport (macOS): lower for 30 s after macOS's memory pressure notifications.
            if (instance.IsIntegrated()) {
                PollMemoryPressure();
                if (SteadySeconds() < pressure_until) {
                    budget = budget / 100 * pressure_percent;
                }
            }
#endif
            if (budget != 0) {
                trigger_gc_memory = budget / 10 * 7;
                pressure_gc_memory = budget / 100 * 85;
                critical_gc_memory = budget / 100 * 95;
            }
        }
    }
    BbStats::gc_used_bytes.store(total_used_memory, std::memory_order_relaxed);
    BbStats::gc_trigger_bytes.store(trigger_gc_memory, std::memory_order_relaxed);
    BbStats::gc_critical_bytes.store(critical_gc_memory, std::memory_order_relaxed);
    // The game's data has a share of VRAM of its own (BufferCache::LayerMirrorFloor, a quarter of
    // the budget): while its copies hold less, images make room, so the game's geometry is read
    // from VRAM and not over the bus (GTX 1050, 2 GB: the texture cache held the VRAM, 6-150 MiB of
    // copies, the G-buffer took 15 ms reading vertices over PCIe). At most half of each mark.
    u64 pressure_mark = pressure_gc_memory, critical_mark = critical_gc_memory;
    if (instance.CanReportMemoryUsage() && !instance.IsIntegrated() && BbGuestMemory::LayerMemory()) {
        const u64 budget = instance.GetTotalMemoryBudget();
        const u64 floor = VideoCore::BufferCache::LayerMirrorFloor(budget);
        const u64 mirrors = BbStats::residency_alloc_bytes.load(std::memory_order_relaxed);
        if (mirrors < floor &&
            BbStats::mirror_copies_waiting.load(std::memory_order_relaxed)) {
            const u64 lack =
                std::min(floor - mirrors, VideoCore::BufferCache::LayerMirrorHeadroom(budget));
            pressure_mark -= std::min(lack, pressure_mark / 2);
            critical_mark -= std::min(lack, critical_mark / 2);
        }
    }

    // Ages in seconds: gc_tick (a guest submission each, hundreds a second) at each of the last
    // 64 seconds. Once a second: near the driver's budget the collector evicts by submissions.
    const u64 second = SteadySeconds();
    if (second != gc_second) {
        gc_second = second;
        // Small discrete cards: the marks follow the driver's current budget (the startup one was
        // 1.57 GB on the 2 GB laptop, 1.75-1.83 GB later: textures were evicted at 1.1-1.3 GB,
        // 30-75 a second, while 0.4 GB stayed free; 2026-10-25). BB_GC_LIVE_BUDGET=0: startup one.
        static const bool live_budget = !bb_env_off("BB_GC_LIVE_BUDGET");
        if (live_budget && instance.CanReportMemoryUsage() && !instance.IsIntegrated() &&
            instance.GetTotalMemoryBudget() <= (u64{4} << 30)) {
            if (const u64 now_budget = instance.GetDeviceMemoryBudgetNow(); now_budget != 0) {
                UpdateMemoryBudget(now_budget);
                // With room for an area load on top (new mirrors and staging before the old ones go:
                // 300-400 MiB at once): 75 % and 85 % of the current budget, not 80 % and 90 %
                // (VRAM went to 2 GB of 1.75 on the laptop, the driver paging).
                pressure_gc_memory = std::min<u64>(pressure_gc_memory, now_budget / 100 * 75);
                critical_gc_memory = std::min<u64>(critical_gc_memory, now_budget / 100 * 85);
            }
        }
        // Freed images kept for reuse (HostImage::TrimRecycled): an eighth of the budget at most, a
        // sixteenth past the pressure mark, none past the critical one (they count in the usage).
        const u64 recycle_budget = instance.GetTotalMemoryBudget();
        HostImage::TrimRecycled(total_used_memory >= critical_mark   ? 0
                                : total_used_memory >= pressure_mark ? recycle_budget / 16
                                                                     : recycle_budget / 8);
        // Spare images made ahead (image_spares.h): their own cap, halved past the pressure mark.
        ImageSpares::Trim(total_used_memory >= critical_mark   ? 0
                          : total_used_memory >= pressure_mark ? recycle_budget / 64
                                                               : recycle_budget / 32);
        if (instance.CanReportMemoryUsage() && !instance.IsIntegrated()) {
            const u64 budget = instance.GetDeviceMemoryBudgetNow();
            if (budget != 0 && total_used_memory >= budget / 100 * 92 &&
                vram_short_until.load(std::memory_order_relaxed) < second + 2) {
                vram_short_until.store(second + 2, std::memory_order_relaxed);
            }
        }
        BbStats::coarse_second.store(u32(second), std::memory_order_relaxed);
        ReportPartialUploads();
        gc_tick_at_second[second % gc_tick_at_second.size()] = gc_tick;
    }
    if (BbToggle::Disabled(BbToggle::TextureCollector) || total_used_memory < trigger_gc_memory) {
        return;
    }

    // Below the pressure mark an image goes once unused for BB_GC_IDLE_SECONDS (20): the
    // textures of an area left behind. Under pressure after BB_GC_PRESSURE_IDLE_SECONDS (5), over
    // the critical mark after 1 s, and only then by submissions (80/160 ticks): textures off
    // screen for a moment were evicted and uploaded again when the camera turned back, and the
    // frame rate fell the longer one played.
    static const u64 idle_seconds = std::clamp<u64>(bb_env_int("BB_GC_IDLE_SECONDS", 20), 1, 63);
    static const u64 pressure_idle_seconds =
        std::clamp<u64>(bb_env_int("BB_GC_PRESSURE_IDLE_SECONDS", 5), 0, 63);
    const auto tick_seconds_ago = [&](u64 seconds) {
        return gc_tick_at_second[(second - seconds) % gc_tick_at_second.size()];
    };
    const u64 idle_tick = tick_seconds_ago(idle_seconds);

    std::scoped_lock lock{mutex};
    bool pressured = false;
    bool aggressive = false;
    u64 below_tick = 0;
    size_t deletions = 0;
    u32 visited = 0;
    // `emergency`: over the critical mark after what was unused for a second went.
    const auto configure = [&](bool allow_aggressive, bool emergency = false) {
        pressured = total_used_memory >= pressure_mark;
        aggressive = allow_aggressive && total_used_memory >= critical_mark;
        below_tick = gc_tick - std::min<u64>(aggressive ? 160 : pressured ? 80 : 16, gc_tick);
        if (!pressured && !aggressive) {
            below_tick = std::min(below_tick, idle_tick);
        } else if (!emergency && second >= vram_short_until.load(std::memory_order_relaxed)) {
            below_tick =
                std::min(below_tick, tick_seconds_ago(aggressive ? 1 : pressure_idle_seconds));
        }
        deletions = aggressive ? 40 : pressured ? 20 : 10;
        visited = 0;
    };
    const auto evict = [&](ImageId image_id) {
        if (deletions == 0 || ++visited > 256) {
            return true;
        }
        Image& image = slot_images[image_id];
        const bool write_back = KeepsGpuData(image, pressured && !image.info.IsTiled());
        // Images that cannot go now (tiled GPU-written ones cannot be written back; GPU-written
        // ones only under pressure) neither use up the deletions nor stay first in line: the
        // oldest ten being such targets stopped the collector for good.
        if ((write_back && image.info.IsTiled()) || (write_back && !pressured)) {
            lru_cache.Touch(image.lru_id, gc_tick);
            BbStats::gc_kept_images.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        --deletions;
        if (write_back) {
            // Synchronously, while the image still watches its pages: a deferred write-back
            // landed after they were given up, over whatever the game stored there meanwhile.
            DownloadImageMemory(image_id, true);
            ++gc_downloads;
        }
        ++gc_evictions;
        BbStats::gc_freed_images.fetch_add(1, std::memory_order_relaxed);
        FreeImage(image_id);
        if (total_used_memory < critical_mark) {
            if (aggressive) {
                deletions >>= 2;
                aggressive = false;
                return false;
            }
            if (pressured && total_used_memory < pressure_mark) {
                deletions >>= 1;
                pressured = false;
            }
        }
        return false;
    };

    // bbport (macOS): over the critical mark even without any cached image (the rest of the
    // usage: buffers, the driver's), evicting the images in use (the aggressive
    // passes below: idle for a second, then a moment) cannot get under it:
    // they were only uploaded again, every tick. The images are taken at the larger of their
    // guest size and all Vulkan images' memory (scaled targets are larger than the guest's).
    // BB_GC_THRASH_GUARD=0: as on Linux.
    bool hopeless = false;
#ifdef __APPLE__
    static const bool thrash_guard = !bb_env_off("BB_GC_THRASH_GUARD");
    const u64 cached_images = std::max(BbStats::live_image_bytes.load(std::memory_order_relaxed),
                                       BbStats::vk_image_bytes.load(std::memory_order_relaxed));
    hopeless = thrash_guard && instance.IsIntegrated() &&
               total_used_memory - std::min(cached_images, total_used_memory) >= critical_mark;
    if (hopeless) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::printf("Texture cache: %llu MiB in use without its %llu MiB of images, over the "
                        "critical mark (%llu MiB): images in use are not evicted for it "
                        "(BB_GC_THRASH_GUARD=0: they are)\n",
                        (unsigned long long)((total_used_memory - cached_images) >> 20),
                        (unsigned long long)(cached_images >> 20),
                        (unsigned long long)(critical_mark >> 20));
        }
    }
#endif
    configure(false);
    lru_cache.ForEachItemBelow(below_tick, evict);
    if (total_used_memory >= critical_mark && !hopeless) {
        configure(true);
        lru_cache.ForEachItemBelow(below_tick, evict);
    }
    if (total_used_memory >= critical_mark && !hopeless) {
        // Still over it: what was used a moment ago goes too (out of memory otherwise).
        configure(true, true);
        lru_cache.ForEachItemBelow(below_tick, evict);
    }
    // Evictions under pressure, at most every 5 s.
    if (pressured || gc_downloads != 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - gc_report_time >= std::chrono::seconds(5)) {
            std::printf("Texture cache: memory pressure, %llu of %llu MiB (critical %llu): "
                        "%llu images evicted, %llu written back since the last report\n",
                        (unsigned long long)(total_used_memory >> 20),
                        (unsigned long long)(pressure_mark >> 20),
                        (unsigned long long)(critical_mark >> 20),
                        (unsigned long long)gc_evictions, (unsigned long long)gc_downloads);
            gc_report_time = now;
            gc_evictions = gc_downloads = 0;
        }
    }
}

void TextureCache::GarbageCollectSamplers() {
    const u64 used = samplers.size();
    if (used < trigger_gc_samplers) {
        return;
    }
    std::scoped_lock lock{samplers_mutex};
    size_t deletions = 0;
    u64 below_tick = 0;
    const auto configure = [&](bool allow_aggressive) {
        const bool pressured = used >= pressure_gc_samplers;
        const bool aggressive = allow_aggressive && used >= critical_gc_samplers;
        below_tick = gc_tick - std::min<u64>(aggressive ? 160 : pressured ? 80 : 16, gc_tick);
        deletions = aggressive ? 40 : pressured ? 20 : 10;
    };
    const auto evict = [&](u64 key) {
        if (deletions == 0) {
            return true;
        }
        --deletions;
        sampler_lru.Free(samplers.at(key).lru_id);
        samplers.erase(key);
        return false;
    };
    configure(false);
    sampler_lru.ForEachItemBelow(below_tick, evict);
    if (used >= critical_gc_samplers) {
        configure(true);
        sampler_lru.ForEachItemBelow(below_tick, evict);
    }
}

} // namespace VideoCore
