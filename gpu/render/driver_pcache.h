// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the driver's VkPipelineCache kept on disk, user/cache/<serial>/driver.pcache.
// The Vulkan header of the data names the vendor, the device and the pipeline cache UUID: a cache
// of another driver/GPU is not loaded (an empty one is made instead). Saving runs on its own
// thread, at most once a minute while pipelines are compiled, and once on the way out; the file
// is written to a temporary name and renamed, so a crash leaves the previous one. BB_DRIVER_PCACHE
// =0 turns it off; BB_DRIVER_PCACHE_MAX_MB (512 by default) bounds the loaded and saved size.
#pragma once

#include <condition_variable>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stop_token>
#include <thread>

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class Instance;

namespace DriverPcache {

/// BB_DRIVER_PCACHE=0: neither loading nor saving.
[[nodiscard]] bool Enabled();

/// The device's pipeline cache, with the file's data when it is this device's and fits
/// BB_DRIVER_PCACHE_MAX_MB. Never fails: without usable data, an empty cache is made.
[[nodiscard]] vk::UniquePipelineCache Create(const Instance& instance);

/// Vulkan needs host access to a pipeline cache synchronized: pipeline creation holds this
/// shared, vkGetPipelineCacheData holds it exclusively. Pipeline creation still runs on several
/// threads at once.
[[nodiscard]] std::shared_mutex& CacheMutex();

/// Copies the cache to disk periodically and on destruction. The device and the cache must
/// outlive it (PipelineCache destroys it before its own pipeline cache).
class Saver {
public:
    Saver(const Instance& instance, vk::PipelineCache cache);
    ~Saver();
    Saver(const Saver&) = delete;
    Saver& operator=(const Saver&) = delete;

    /// Writes the current contents now (no more often than needed: an unchanged cache is not
    /// rewritten).
    void SaveNow();

private:
    void Run(std::stop_token stop);

    vk::Device device;
    vk::PipelineCache cache;
    std::filesystem::path path;
    u64 max_bytes = 0;
    vk::PhysicalDeviceProperties properties;
    u64 last_hash = 0;
    /// Oversize data is reported once, not every minute.
    bool oversize_reported = false;
    std::mutex save_mutex;
    std::mutex wake_mutex;
    std::condition_variable_any wake;
    std::jthread thread;
};

/// The paths that exit the process without running destructors (the window closed): writes the
/// active saver's cache first.
void SaveOnExit();

} // namespace DriverPcache
} // namespace Vulkan
