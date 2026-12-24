// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the driver's pipeline cache on disk (driver_pcache.h).

#include "render/driver_pcache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include <xxhash.h>

#include "common/assert.h"
#include "common/elf_info.h"
#include "common/io_file.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "common/thread.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace Vulkan::DriverPcache {

namespace {

constexpr u32 FileMagic = 0x50434242u; // "BBCP"
constexpr u16 FileVersion = 1u;
/// The Vulkan pipeline cache header of the specification (VkPipelineCacheHeaderVersionOne):
/// header size, version, vendor, device, pipeline cache UUID. Its UUID changes with the driver
/// build, so a driver update makes the file unusable, as intended.
constexpr std::size_t VulkanHeaderSize = 32;
constexpr std::size_t MaxMbDefault = 512;
/// A broken BB_DRIVER_PCACHE_MAX_MB must not shift a value into nonsense: at most 1 TiB.
constexpr long long MaxMbLimit = 1 << 20;

#pragma pack(push, 1)
/// Our wrapper around the Vulkan data: the cache alone has no integrity check, and a cut-short
/// file would otherwise be handed to the driver.
struct FileHeader {
    u32 magic;
    u16 version;
    u16 reserved;
    u32 data_size;
    u64 data_hash;
};
#pragma pack(pop)
static_assert(sizeof(FileHeader) == 20);

u64 MaxBytes() {
    long long mb = MaxMbDefault;
    if (const char* env = bb_env("BB_DRIVER_PCACHE_MAX_MB"); env && *env) {
        char* end = nullptr;
        const long long parsed = std::strtoll(env, &end, 10);
        if (end != env && *end == '\0' && parsed >= 0 && parsed <= MaxMbLimit) {
            mb = parsed; // 0: no limit
        }
    }
    return mb == 0 ? 0 : u64(mb) << 20;
}

std::filesystem::path CachePath() {
#if defined(__APPLE__) && !defined(__x86_64__)
    // bbport (macOS): the native GPU process's driver (arm64) next to its shader cache
    // (<serial>-arm64), so the in-process x86-64 driver's cache is not replaced by it.
    return Common::FS::GetUserPath(Common::FS::PathType::CacheDir) /
           std::filesystem::path{std::string{Common::ElfInfo::Instance().GameSerial()} + "-arm64"} /
           "driver.pcache";
#else
    return Common::FS::GetUserPath(Common::FS::PathType::CacheDir) /
           std::filesystem::path{Common::ElfInfo::Instance().GameSerial()} / "driver.pcache";
#endif
}

u32 ReadU32(const u8* data) {
    u32 value;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

/// Whether the file holds a pipeline cache of this device (the checks the driver's own loader
/// makes): the Vulkan header and our data size and checksum.
bool MatchesDevice(std::span<const u8> data, const vk::PhysicalDeviceProperties& properties) {
    if (data.size() < VulkanHeaderSize) {
        return false;
    }
    const u32 header_size = ReadU32(data.data());
    const u32 header_version = ReadU32(data.data() + 4);
    if (header_size < VulkanHeaderSize || header_size > data.size() ||
        header_version != VK_PIPELINE_CACHE_HEADER_VERSION_ONE) {
        return false;
    }
    if (ReadU32(data.data() + 8) != properties.vendorID ||
        ReadU32(data.data() + 12) != properties.deviceID) {
        return false;
    }
    return std::memcmp(data.data() + 16, properties.pipelineCacheUUID.data(), VK_UUID_SIZE) == 0;
}

std::vector<u8> LoadFile(const std::filesystem::path& path, u64 max_bytes,
                         const vk::PhysicalDeviceProperties& properties) {
    const Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read};
    if (!file.IsOpen()) {
        return {};
    }
    const u64 size = file.GetSize();
    if (size < sizeof(FileHeader)) {
        if (size != 0) {
            LOG_WARNING(Render, "Driver pipeline cache: {} is too short, compiling from scratch",
                        path.string());
        }
        return {};
    }
    const u64 data_size = size - sizeof(FileHeader);
    if (data_size > UINT32_MAX) {
        LOG_WARNING(Render, "Driver pipeline cache: {} is over 4 GiB, compiling from scratch",
                    path.string());
        return {};
    }
    if (max_bytes != 0 && data_size > max_bytes) {
        LOG_INFO(Render, "Driver pipeline cache: {} is {} MiB, over BB_DRIVER_PCACHE_MAX_MB: not "
                         "loaded",
                 path.string(), data_size >> 20);
        return {};
    }
    std::vector<u8> bytes(size);
    if (file.Read(bytes) != bytes.size()) {
        LOG_WARNING(Render, "Driver pipeline cache: cannot read {}", path.string());
        return {};
    }
    FileHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (header.magic != FileMagic || header.version != FileVersion || header.data_size != data_size ||
        header.data_hash != XXH3_64bits(bytes.data() + sizeof(FileHeader), data_size)) {
        LOG_WARNING(Render, "Driver pipeline cache: damaged {}, compiling from scratch", path.string());
        return {};
    }
    std::vector<u8> data(bytes.begin() + sizeof(FileHeader), bytes.end());
    if (!MatchesDevice(data, properties)) {
        if (data.size() < VulkanHeaderSize) {
            LOG_WARNING(Render, "Driver pipeline cache: {} has no Vulkan header, compiling from "
                                "scratch",
                        path.string());
        } else {
            LOG_INFO(Render,
                     "Driver pipeline cache: another driver or GPU (file {} {:x}, this {} {:x}); "
                     "an empty one is made",
                     ReadU32(data.data() + 8), ReadU32(data.data() + 12), properties.vendorID,
                     properties.deviceID);
        }
        return {};
    }
    return data;
}

bool WriteFile(const std::filesystem::path& path, std::span<const u8> data) {
    if (data.size() > UINT32_MAX) {
        LOG_WARNING(Render, "Driver pipeline cache: over 4 GiB, not saved");
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    FileHeader header{.magic = FileMagic,
                      .version = FileVersion,
                      .reserved = 0,
                      .data_size = u32(data.size()),
                      .data_hash = XXH3_64bits(data.data(), data.size())};
    std::vector<u8> bytes(sizeof(header) + data.size());
    std::memcpy(bytes.data(), &header, sizeof(header));
    std::memcpy(bytes.data() + sizeof(header), data.data(), data.size());

    auto temp = path;
    temp += ".tmp";
    bool written = false;
    {
        const Common::FS::IOFile file{temp, Common::FS::FileAccessMode::Create};
        written = file.IsOpen() && file.Write(bytes) == bytes.size();
    }
    if (!written) {
        LOG_ERROR(Render, "Driver pipeline cache: cannot write {}", temp.string());
        return false;
    }
    // POSIX rename replaces the target. Some C++ libraries on Windows (MSYS2's libc++ among
    // them) refuse an existing target with "file exists": the old file is removed and the new one
    // renamed in its place then. Between the two there is no file, but a crash at that point only
    // costs the next start's cached compilations; the previous file is never left half-written.
    std::filesystem::rename(temp, path, ec);
#ifdef _WIN32
    if (ec == std::errc::file_exists) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        ec.clear();
        std::filesystem::rename(temp, path, ec);
    }
#endif
    if (ec) {
        LOG_ERROR(Render, "Driver pipeline cache: cannot replace {}: {}", path.string(), ec.message());
        std::filesystem::remove(temp, ec);
        return false;
    }
    return true;
}

/// The one saver the exit hook writes (a process has a presenter, and shader-stats a local one).
std::mutex registry_mutex;
/// Pipeline creation holds it shared; vkGetPipelineCacheData holds it exclusively.
std::shared_mutex cache_mutex;
Saver* active_saver = nullptr;

} // namespace

std::shared_mutex& CacheMutex() {
    return cache_mutex;
}

bool Enabled() {
    return !bb_env_off("BB_DRIVER_PCACHE");
}

vk::UniquePipelineCache Create(const Instance& instance) {
    const bool enabled = Enabled();
    std::vector<u8> data;
    if (enabled) {
        data = LoadFile(CachePath(), MaxBytes(), instance.GetProperties());
    }
    const vk::Device device = instance.GetDevice();
    const auto make = [&](bool with_data) {
        vk::PipelineCacheCreateInfo create_info{};
        if (with_data) {
            create_info.initialDataSize = data.size();
            create_info.pInitialData = data.data();
        }
        return device.createPipelineCacheUnique(create_info);
    };
    auto created = make(!data.empty());
    bool loaded = !data.empty();
    if (created.result != vk::Result::eSuccess && loaded) {
        // A file the driver rejects must not stop the game: an empty cache is still a cache.
        LOG_WARNING(Render, "Driver pipeline cache: the driver refused the file ({}); an empty one "
                            "is made",
                    vk::to_string(created.result));
        loaded = false;
        created = make(false);
    }
    ASSERT_MSG(created.result == vk::Result::eSuccess, "Failed to create pipeline cache: {}",
               vk::to_string(created.result));
    if (!enabled) {
        LOG_INFO(Render, "Driver pipeline cache off (BB_DRIVER_PCACHE=0)");
    } else if (loaded) {
        LOG_INFO(Render, "Driver pipeline cache: {} MiB loaded from {}", data.size() >> 20,
                 CachePath().string());
    } else {
        LOG_INFO(Render, "Driver pipeline cache: starting empty ({})", CachePath().string());
    }
    return std::move(created.value);
}

void SaveOnExit() {
    // The saver must stay alive for the whole call: the registry lock is held through it (the
    // destructor takes the same lock before its object goes away).
    std::scoped_lock lock{registry_mutex};
    if (active_saver) {
        active_saver->SaveNow();
    }
}

Saver::Saver(const Instance& instance, vk::PipelineCache cache_)
    : device{instance.GetDevice()}, cache{cache_}, path{CachePath()}, max_bytes{MaxBytes()},
      properties{instance.GetProperties()} {
    thread = std::jthread([this](std::stop_token stop) { Run(stop); });
    {
        std::scoped_lock lock{registry_mutex};
        active_saver = this;
    }
}

Saver::~Saver() {
    {
        std::scoped_lock lock{registry_mutex};
        if (active_saver == this) {
            active_saver = nullptr;
        }
    }
    if (thread.joinable()) {
        thread.request_stop();
        wake.notify_all();
        thread.join();
    }
    SaveNow();
}

void Saver::Run(std::stop_token stop) {
    Common::SetCurrentThreadName("bb:DriverPCache");
    std::unique_lock lock{wake_mutex};
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    for (;;) {
        // Not more often than once a minute; a spurious wake waits for the same deadline.
        if (wake.wait_until(lock, stop, deadline, [] { return false; }) || stop.stop_requested()) {
            return; // asked to stop
        }
        if (std::chrono::steady_clock::now() < deadline) {
            continue;
        }
        lock.unlock();
        SaveNow();
        lock.lock();
        deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    }
}

void Saver::SaveNow() {
    std::scoped_lock lock{save_mutex};
    vk::Result result;
    std::vector<u8> data;
    {
        // Vulkan requires host access to the cache to be externally synchronized with pipeline
        // creation, which takes the same lock shared (on several threads at once).
        std::unique_lock cache_lock{CacheMutex()};
        auto snapshot = device.getPipelineCacheData(cache);
        result = snapshot.result;
        data = std::move(snapshot.value);
    }
    if (result != vk::Result::eSuccess) {
        LOG_WARNING(Render, "Driver pipeline cache: cannot read its data ({})", vk::to_string(result));
        return;
    }
    if (data.empty()) {
        return; // no pipelines yet
    }
    if (!MatchesDevice(data, properties)) {
        // A torn snapshot while pipelines compile: not written, the next tick tries again.
        LOG_WARNING(Render, "Driver pipeline cache: the driver returned no usable header; not saved");
        return;
    }
    if (max_bytes != 0 && data.size() > max_bytes) {
        if (!std::exchange(oversize_reported, true)) {
            LOG_WARNING(Render, "Driver pipeline cache: {} MiB is over BB_DRIVER_PCACHE_MAX_MB; not "
                                "saved",
                        data.size() >> 20);
        }
        return;
    }
    const u64 hash = XXH3_64bits(data.data(), data.size());
    if (hash == last_hash) {
        return; // nothing compiled since the last write
    }
    if (!WriteFile(path, data)) {
        return;
    }
    last_hash = hash;
    LOG_INFO(Render, "Driver pipeline cache: {} MiB written to {}", data.size() >> 20, path.string());
}

} // namespace Vulkan::DriverPcache
