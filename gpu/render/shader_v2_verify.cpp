// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/shader_v2_verify.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <vulkan/vulkan_format_traits.hpp>

#include "bbport_toggles.h"
#include "buffers/buffer.h"
#include "render/scheduler.h"
#include "shim/bb_env.h"
#include "vulkan/instance.h"

namespace Vulkan::ShaderV2 {

namespace {

/// How a colour format's texels are compared on the host.
enum class Kind { Unorm, Snorm, Float, Other };

struct FormatInfo {
    u32 channels = 4;
    u32 bits = 8;
    Kind kind = Kind::Other;
    vk::Format format = vk::Format::eUndefined;
};

FormatInfo Classify(vk::Format format) {
    using vk::Format;
    switch (format) {
    case Format::eR8G8B8A8Unorm:
    case Format::eB8G8R8A8Unorm:
        return {4, 8, Kind::Unorm, format};
    case Format::eR8G8B8A8Srgb:
    case Format::eB8G8R8A8Srgb:
        return {4, 8, Kind::Unorm, format};
    case Format::eR8G8B8A8Snorm:
        return {4, 8, Kind::Snorm, format};
    case Format::eR16G16B16A16Unorm:
        return {4, 16, Kind::Unorm, format};
    case Format::eR16G16B16A16Snorm:
        return {4, 16, Kind::Snorm, format};
    case Format::eR16G16B16A16Sfloat:
        return {4, 16, Kind::Float, format};
    case Format::eR32G32B32A32Sfloat:
        return {4, 32, Kind::Float, format};
    case Format::eA2B10G10R10UnormPack32:
        return {4, 10, Kind::Unorm, format};
    default:
        return {4, 8, Kind::Other, format};
    }
}

const char* KindName(Kind kind) {
    switch (kind) {
    case Kind::Unorm:
        return "code";
    case Kind::Snorm:
        return "code";
    case Kind::Float:
        return "float";
    default:
        return "byte";
    }
}

u32 MaxCode(const FormatInfo& info) {
    return info.bits >= 31 ? 0xFFFFFFFFu : ((1u << info.bits) - 1u);
}

/// The largest per-component delta of two texels, in the format's own code units.
u64 TexelDelta(const u8* a, const u8* b, const FormatInfo& info) {
    const u32 bytes = info.channels * info.bits / 8;
    if (info.kind == Kind::Float) {
        return 0; // handled by the caller through the float path
    }
    u64 worst = 0;
    if (info.bits == 8) {
        for (u32 i = 0; i < bytes; ++i) {
            worst = std::max<u64>(worst, std::abs(s32(a[i]) - s32(b[i])));
        }
        return worst;
    }
    if (info.bits == 16) {
        for (u32 i = 0; i < bytes; i += 2) {
            u16 x, y;
            std::memcpy(&x, a + i, 2);
            std::memcpy(&y, b + i, 2);
            worst = std::max<u64>(worst, std::abs(s32(x) - s32(y)));
        }
        return worst;
    }
    // 10-bit components in one 32-bit word (A2B10G10R10 and R10G10B10A2: the same fields,
    // compared channel by channel in their declared order).
    u32 x, y;
    std::memcpy(&x, a, 4);
    std::memcpy(&y, b, 4);
    for (u32 shift = 0; shift < 30; shift += 10) {
        worst = std::max<u64>(worst, std::abs(s32((x >> shift) & 0x3FF) - s32((y >> shift) & 0x3FF)));
    }
    worst = std::max<u64>(worst, std::abs(s32((x >> 30) & 0x3) - s32((y >> 30) & 0x3)));
    return worst;
}

float HalfToFloat(u16 half) {
    // IEEE 754 binary16 -> binary32; the verify path only needs the value, not fast.
    const u32 sign = u32(half & 0x8000) << 16;
    const u32 exponent = (half >> 10) & 0x1F;
    const u32 mantissa = half & 0x3FF;
    u32 bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            // A subnormal: normalise it.
            u32 m = mantissa;
            s32 e = -1;
            while ((m & 0x400) == 0) {
                m <<= 1;
                --e;
            }
            bits = sign | u32(127 + e + 1) << 23 | (u32(m & 0x3FF) << 13);
        }
    } else if (exponent == 0x1F) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | (u32(127 + s32(exponent) - 15) << 23) | (u32(mantissa) << 13);
    }
    return std::bit_cast<float>(bits);
}

float FloatComponent(const u8* texel, u32 index, const FormatInfo& info) {
    if (info.bits == 16) {
        u16 half;
        std::memcpy(&half, texel + index * 2, 2);
        return HalfToFloat(half);
    }
    float value;
    std::memcpy(&value, texel + index * 4, 4);
    return value;
}

} // namespace

Verifier::Verifier(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {
    frames_per_summary = u32(std::max<long long>(1, bb_env_int("BB_SHADER_V2_VERIFY_FRAMES", 1)));
    debug_texels = bb_env_on("BB_SHADER_V2_VERIFY_DUMP") != 0;
}

Verifier::~Verifier() = default;

ScratchPair* Verifier::Targets(vk::Format format, u32 width, u32 height) {
    if (width == 0 || height == 0 || vk::isCompressed(format) || vk::blockSize(format) == 0) {
        return nullptr;
    }
    for (auto& entry : pairs) {
        if (entry->format == format && entry->width == width && entry->height == height) {
            return entry.get();
        }
    }
    auto entry = std::make_unique<ScratchPair>();
    entry->format = format;
    entry->width = width;
    entry->height = height;
    const vk::Device device = instance.GetDevice();
    const u64 bytes = u64(width) * height * vk::blockSize(format);
    for (u32 slot = 0; slot < entry->targets.size(); ++slot) {
        ScratchTarget& target = entry->targets[slot];
        target.image = VideoCore::HostImage{device, instance.GetAllocator()};
        target.image.Create(vk::ImageCreateInfo{
            .imageType = vk::ImageType::e2D,
            .format = format,
            .extent = {width, height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .tiling = vk::ImageTiling::eOptimal,
            .usage = vk::ImageUsageFlagBits::eColorAttachment |
                     vk::ImageUsageFlagBits::eTransferSrc,
            .initialLayout = vk::ImageLayout::eUndefined,
        });
        target.view = Check(device.createImageViewUnique({
            .image = target.image,
            .viewType = vk::ImageViewType::e2D,
            .format = format,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
        }));
        target.host = std::make_unique<VideoCore::Buffer>(instance, 0, bytes,
                                                          VideoCore::MemoryType::HostCached,
                                                          "V2 verify readback");
    }
    pairs.push_back(std::move(entry));
    return pairs.back().get();
}

void Verifier::CopyPair(ScratchPair& pair) {
    const vk::Extent3D extent{pair.width, pair.height, 1};
    for (ScratchTarget& target : pair.targets) {
        scheduler.Record([&target, extent](vk::CommandBuffer cmdbuf) {
            const vk::ImageMemoryBarrier2 to_copy{
                .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
                .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
                .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
                .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                .image = target.image,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            };
            cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_copy});
            const vk::BufferImageCopy copy{
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
                .imageOffset = {0, 0, 0},
                .imageExtent = extent,
            };
            cmdbuf.copyImageToBuffer(vk::Image(target.image), vk::ImageLayout::eTransferSrcOptimal,
                                     target.host->Handle(), copy);
        });
        target.layout = vk::ImageLayout::eTransferSrcOptimal;
    }
}

void Verifier::Compare(u64 ps_hash, ScratchPair& pair) {
    const FormatInfo info = Classify(pair.format);
    Stat& stat = stats[ps_hash];
    stat.format = pair.format;
    stat.width = pair.width;
    stat.height = pair.height;
    const u8* a = pair.targets[0].host->mapped_data.data();
    const u8* b = pair.targets[1].host->mapped_data.data();
    const u64 bytes = u64(pair.width) * pair.height * vk::blockSize(pair.format);
    pair.targets[0].host->Invalidate(0, bytes);
    pair.targets[1].host->Invalidate(0, bytes);
    const u32 texel_bytes = u32(vk::blockSize(pair.format));
    const u64 texels = u64(pair.width) * pair.height;
    u64 differing = 0;
    u64 max_code = 0;
    double max_float = 0.0;
    std::array<u64, 4> channel_max{};
    for (u64 i = 0; i < texels; ++i) {
        const u8* ta = a + i * texel_bytes;
        const u8* tb = b + i * texel_bytes;
        if (std::memcmp(ta, tb, texel_bytes) == 0) {
            continue;
        }
        ++differing;
        if (debug_texels && stat.draws == 0 && differing <= 4) {
            std::printf("V2 verify:   texel %llu,%llu old", (unsigned long long)(i % pair.width),
                        (unsigned long long)(i / pair.width));
            for (u32 c = 0; c < texel_bytes; ++c) {
                std::printf(" %02x", ta[c]);
            }
            std::printf(" v2");
            for (u32 c = 0; c < texel_bytes; ++c) {
                std::printf(" %02x", tb[c]);
            }
            std::printf("\n");
        }
        if (info.kind == Kind::Float) {
            for (u32 c = 0; c < info.channels; ++c) {
                const float x = FloatComponent(ta, c, info);
                const float y = FloatComponent(tb, c, info);
                const double delta = std::fabs(double(x) - double(y));
                if (std::isfinite(delta)) {
                    max_float = std::max(max_float, delta);
                }
            }
        } else {
            max_code = std::max(max_code, TexelDelta(ta, tb, info));
            // 8-bit targets are the game's scene colours: which channel is wrong tells the
            // diagnosis (a broken epilogue's alpha, a swizzle, the colour itself).
            if (info.bits == 8) {
                for (u32 c = 0; c < 4; ++c) {
                    channel_max[c] = std::max<u64>(
                        channel_max[c], std::abs(s32(ta[c]) - s32(tb[c])));
                }
            }
        }
    }
    ++stat.draws;
    ++draws;
    stat.pixels += differing;
    stat.total += texels;
    stat.max_code = std::max(stat.max_code, max_code);
    stat.max_float = std::max(stat.max_float, max_float);
    if (differing != 0 && stat.draws <= 3) {
        std::printf("V2 verify: ps %016llx draw %ux%u %s: %llu of %llu pixels differ, max |d| = ",
                    static_cast<unsigned long long>(ps_hash), pair.width, pair.height,
                    vk::to_string(pair.format).c_str(),
                    static_cast<unsigned long long>(differing),
                    static_cast<unsigned long long>(texels));
        if (info.kind == Kind::Float) {
            std::printf("%g\n", max_float);
        } else if (info.bits == 8) {
            std::printf("%llu of %u (channels %llu,%llu,%llu,%llu)\n",
                        static_cast<unsigned long long>(max_code), MaxCode(info),
                        static_cast<unsigned long long>(channel_max[0]),
                        static_cast<unsigned long long>(channel_max[1]),
                        static_cast<unsigned long long>(channel_max[2]),
                        static_cast<unsigned long long>(channel_max[3]));
        } else {
            std::printf("%llu of %u\n", static_cast<unsigned long long>(max_code),
                        MaxCode(info));
        }
    }
    // The presented-frame counter: gpu_frames moves only when the upscaler's frame begins, and
    // BB_SHADER_V2=verify runs with the upscaler off (its redirects are not verified).
    const u64 frame = BbStats::frame_number.load(std::memory_order_relaxed);
    if (frame != printed_frame) {
        printed_frame = frame;
        ++frames;
        if (frames % frames_per_summary == 0) {
            Summary();
        }
    }
}

void Verifier::Summary() {
    std::printf("V2 verify: %llu draws compared on the host, %zu programs\n",
                static_cast<unsigned long long>(draws), stats.size());
    for (const auto& [ps_hash, stat] : stats) {
        const FormatInfo info = Classify(stat.format);
        std::printf("V2 verify:   ps %016llx %ux%u %s: %llu draws, %llu of %llu pixels differ "
                    "(%.3f%%), max |d| = ",
                    static_cast<unsigned long long>(ps_hash), stat.width, stat.height,
                    vk::to_string(stat.format).c_str(),
                    static_cast<unsigned long long>(stat.draws),
                    static_cast<unsigned long long>(stat.pixels),
                    static_cast<unsigned long long>(stat.total),
                    stat.total != 0 ? 100.0 * double(stat.pixels) / double(stat.total) : 0.0);
        if (info.kind == Kind::Float) {
            std::printf("%g\n", stat.max_float);
        } else {
            std::printf("%llu of %u (%s)\n", static_cast<unsigned long long>(stat.max_code),
                        MaxCode(info), KindName(info.kind));
        }
    }
    std::fflush(stdout);
}

} // namespace Vulkan::ShaderV2
