// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "upscale/vk_camera_motion.h"
#include "shim/bb_env.h"
#include "upscale/camera_matrices.h"
#include "upscale/motion_history.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "bbport_toggles.h"
#include <fmt/format.h>
#include <string>

#include "bbgpu/shaders/camera_motion_comp.h"
#include "bbgpu/shaders/camera_motion_debug_comp.h"
#include "vulkan/instance.h"
#include "upscale/vk_object_motion.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "vulkan/shader_module.h"
#include "textures/texture_cache.h"

namespace Vulkan {

namespace {

struct PushConstants {
    std::array<float, 12> reproject;
    std::array<float, 4> proj;
    std::array<float, 4> prev_proj;
    std::array<float, 2> size;
    std::array<float, 2> jitter;
    std::array<float, 2> previous_jitter;
    u32 mode;
};

/// a * b for 3x4 affine matrices (rows [R | t]).
std::array<float, 12> Multiply(const std::array<float, 12>& a, const std::array<float, 12>& b) {
    std::array<float, 12> out{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            float v = c == 3 ? a[r * 4 + 3] : 0.0f;
            for (int k = 0; k < 3; ++k) {
                v += a[r * 4 + k] * b[k * 4 + c];
            }
            out[r * 4 + c] = v;
        }
    }
    return out;
}

/// The inverse of a 3x4 affine matrix [M | t]: [M^-1 | -M^-1 t].
std::array<float, 12> InverseAffine(const std::array<float, 12>& m) {
    const float a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9],
                i = m[10];
    const float det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (std::abs(det) < 1e-12f) {
        return m;
    }
    const float s = 1.0f / det;
    const std::array<float, 9> r = {(e * i - f * h) * s, (c * h - b * i) * s, (b * f - c * e) * s,
                                    (f * g - d * i) * s, (a * i - c * g) * s, (c * d - a * f) * s,
                                    (d * h - e * g) * s, (b * g - a * h) * s, (a * e - b * d) * s};
    std::array<float, 12> out{};
    for (int row = 0; row < 3; ++row) {
        out[row * 4 + 0] = r[row * 3 + 0];
        out[row * 4 + 1] = r[row * 3 + 1];
        out[row * 4 + 2] = r[row * 3 + 2];
        out[row * 4 + 3] = -(r[row * 3 + 0] * m[3] + r[row * 3 + 1] * m[7] + r[row * 3 + 2] * m[11]);
    }
    return out;
}

} // namespace

CameraMotion::CameraMotion(const Instance& instance_, Scheduler& scheduler_,
                           VideoCore::TextureCache& texture_cache_, Runtime& runtime_)
    : instance{instance_}, scheduler{scheduler_}, texture_cache{texture_cache_}, runtime{runtime_} {
    debug_overlay = bb_env_on("BB_DEBUG_MOTION");
    const char* upscaler = bb_env("BB_UPSCALER");
    // The upscaler can be switched on from the menu at any time: the camera is always tracked
    // unless BB_UPSCALER=none.
    for_upscaler = !(upscaler && std::strcmp(upscaler, "none") == 0);
    const auto device = instance.GetDevice();
    if (for_upscaler) {
        const std::array<vk::DescriptorSetLayoutBinding, 3> motion_bindings = {{
            {.binding = 0,
             .descriptorType = vk::DescriptorType::eSampledImage,
             .descriptorCount = 1,
             .stageFlags = vk::ShaderStageFlagBits::eCompute},
            {.binding = 1,
             .descriptorType = vk::DescriptorType::eStorageImage,
             .descriptorCount = 1,
             .stageFlags = vk::ShaderStageFlagBits::eCompute},
            {.binding = 2,
             .descriptorType = vk::DescriptorType::eSampledImage,
             .descriptorCount = 1,
             .stageFlags = vk::ShaderStageFlagBits::eCompute},
        }};
        motion_desc_layout = Check(device.createDescriptorSetLayoutUnique({
            .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
            .bindingCount = static_cast<u32>(motion_bindings.size()),
            .pBindings = motion_bindings.data(),
        }));
        const vk::PushConstantRange range{.stageFlags = vk::ShaderStageFlagBits::eCompute,
                                          .offset = 0,
                                          .size = sizeof(PushConstants)};
        motion_pipeline_layout = Check(device.createPipelineLayoutUnique({
            .setLayoutCount = 1,
            .pSetLayouts = &*motion_desc_layout,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &range,
        }));
        const auto motion_module = CompileSPV(CAMERA_MOTION_COMP, device);
        motion_pipeline = Check(device.createComputePipelineUnique(
            {}, vk::ComputePipelineCreateInfo{
                    .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                              .module = motion_module,
                              .pName = "main"},
                    .layout = *motion_pipeline_layout,
                }));
        device.destroyShaderModule(motion_module);
    }
    if (!debug_overlay) {
        return;
    }
    const std::array<vk::DescriptorSetLayoutBinding, 4> bindings = {{
        {.binding = 0,
         .descriptorType = vk::DescriptorType::eSampledImage,
         .descriptorCount = 1,
         .stageFlags = vk::ShaderStageFlagBits::eCompute},
        {.binding = 1,
         .descriptorType = vk::DescriptorType::eStorageImage,
         .descriptorCount = 1,
         .stageFlags = vk::ShaderStageFlagBits::eCompute},
        {.binding = 2,
         .descriptorType = vk::DescriptorType::eStorageBuffer,
         .descriptorCount = 1,
         .stageFlags = vk::ShaderStageFlagBits::eCompute},
        {.binding = 3,
         .descriptorType = vk::DescriptorType::eStorageBuffer,
         .descriptorCount = 1,
         .stageFlags = vk::ShaderStageFlagBits::eCompute},
    }};
    desc_layout = Check(device.createDescriptorSetLayoutUnique({
        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    }));
    const vk::PushConstantRange push_range{
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(PushConstants),
    };
    pipeline_layout = Check(device.createPipelineLayoutUnique({
        .setLayoutCount = 1,
        .pSetLayouts = &*desc_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_range,
    }));
    const auto module = CompileSPV(CAMERA_MOTION_DEBUG_COMP, device);
    overlay_pipeline = Check(device.createComputePipelineUnique(
        {}, vk::ComputePipelineCreateInfo{
                .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                          .module = module,
                          .pName = "main"},
                .layout = *pipeline_layout,
            }));
    device.destroyShaderModule(module);
    for (auto& frame : frames) {
        frame = std::make_unique<VideoCore::Buffer>(instance, 0, 3840ull * 2160 * 4,
                                                    VideoCore::MemoryType::DeviceLocal);
    }
    std::printf("GPU: camera motion debug overlay on\n");
}

CameraMotion::~CameraMotion() = default;

float CameraMotion::VerticalFov() const noexcept {
    return 2.0f * std::atan(1.0f / std::abs(current.proj[1]));
}

void CameraMotion::CameraVectors(float position[3], float up[3], float right[3],
                                 float forward[3]) const noexcept {
    const auto& m = current.inv_view; // 3x4 rows: the axes in columns 0-2, the position in 3
    if (!current.valid) {
        const float none[3][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}};
        for (int i = 0; i < 3; ++i) {
            position[i] = 0.0f;
            up[i] = none[0][i];
            right[i] = none[1][i];
            forward[i] = none[2][i];
        }
        return;
    }
    // The view looks along +z when depth is 0 in front of it (the near plane at a positive z).
    const float sign = -current.proj[3] / current.proj[2] > 0.0f ? 1.0f : -1.0f;
    for (int i = 0; i < 3; ++i) {
        right[i] = m[i * 4 + 0];
        up[i] = m[i * 4 + 1];
        forward[i] = sign * m[i * 4 + 2];
        position[i] = m[i * 4 + 3];
    }
}

float CameraMotion::Near() const noexcept {
    // depth = zs + zo / z is 0 at the near plane.
    return -current.proj[3] / current.proj[2];
}

void CameraMotion::PrintState(int frame) const {
    const auto print = [](const char* name, const float* v, int n) {
        std::printf(" %s", name);
        for (int i = 0; i < n; ++i) {
            std::printf(" %.9g", v[i]);
        }
    };
    std::printf("Dump camera: frame %d", frame);
    print("view", current.view.data(), 12);
    print("prev_view", previous.view.data(), 12);
    print("proj", current.proj.data(), 4);
    print("prev_proj", previous.proj.data(), 4);
    print("jitter", jitter.data(), 2);
    print("prev_jitter", previous_jitter.data(), 2);
    std::printf("\n");
}

bool CameraMotion::ClipTransforms(std::array<float, 16>& view_to_clip,
                                  std::array<float, 16>& clip_to_prev_clip,
                                  std::array<float, 16>& prev_clip_to_clip) const noexcept {
    if (!current.valid || !previous.valid) {
        return false;
    }
    return CameraMatrices::ClipTransforms(current.view, current.inv_view, current.proj,
                                          previous.view, previous.inv_view, previous.proj,
                                          view_to_clip, clip_to_prev_clip, prev_clip_to_clip);
}

std::array<std::array<float, 4>, 3> CameraMotion::TaaDepthParameters() const noexcept {
    const auto transform = Multiply(previous.view, current.inv_view);
    return {current.proj, previous.proj,
            {transform[8], transform[9], transform[10], transform[11]}};
}

vk::ImageView CameraMotion::ObjectMotionView() const noexcept {
    return object_motion && object_motion->Enabled() ? object_motion->View() : vk::ImageView{};
}

vk::Image CameraMotion::ObjectMotionImage(u32 width, u32 height) const noexcept {
    return object_motion && object_motion->Enabled() ? object_motion->Image(width, height)
                                                      : vk::Image{};
}

void CameraMotion::RecordMotion(vk::ImageView depth_view, vk::ImageView motion_view, u32 width,
                                u32 height) {
    CommitFrameCamera();
    bool object_valid = false;
    const vk::ImageView object_view = object_motion && object_motion->Enabled()
        ? object_motion->PrepareRead(width, height, object_valid) : depth_view;
    const PushConstants push{
        .reproject = Multiply(previous.view, current.inv_view),
        .proj = current.proj,
        .prev_proj = previous.proj,
        .size = {float(width), float(height)},
        .jitter = jitter,
        .previous_jitter = previous_jitter,
        .mode = object_valid ? 1u : 0u,
    };
    // bbport: everything the pass reads is captured: it may be recorded on a recording thread
    // while this thread goes on with the next frame's camera.
    scheduler.RecordCrumb({.name = "camera motion"}, [push, depth_view, motion_view, object_view, width, height,
                      pipeline = *motion_pipeline,
                      layout = *motion_pipeline_layout](vk::CommandBuffer cmdbuf) {
        const vk::DescriptorImageInfo depth_info{.imageView = depth_view,
                                                 .imageLayout = vk::ImageLayout::eGeneral};
        const vk::DescriptorImageInfo motion_info{.imageView = motion_view,
                                                  .imageLayout = vk::ImageLayout::eGeneral};
        const vk::DescriptorImageInfo object_info{.imageView = object_view,
                                                  .imageLayout = vk::ImageLayout::eGeneral};
        const std::array<vk::WriteDescriptorSet, 3> writes = {{
            {.dstBinding = 0,
             .descriptorCount = 1,
             .descriptorType = vk::DescriptorType::eSampledImage,
             .pImageInfo = &depth_info},
            {.dstBinding = 1,
             .descriptorCount = 1,
             .descriptorType = vk::DescriptorType::eStorageImage,
             .pImageInfo = &motion_info},
            {.dstBinding = 2,
             .descriptorCount = 1,
             .descriptorType = vk::DescriptorType::eSampledImage,
             .pImageInfo = &object_info},
        }};
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, writes);
        cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        cmdbuf.dispatch((width + 7) / 8, (height + 7) / 8, 1);
    });
}

void CameraMotion::OnConstants(const float* data) {
    // Scene constants: far plane 3000, 1/far, and the render size.
    if (data[0] != 3000.0f || data[4] < 64.0f || data[5] < 64.0f ||
        std::abs(data[1] * data[0] - 1.0f) > 1e-3f) {
        return;
    }
    // bbport: the first constants of each G-buffer pass are its camera. A frame may have more
    // than one such pass (another camera before the main scene): the camera goes with the pass
    // whose depth the motion vectors use (CommitFrameCamera), not with the frame's first pass.
    if (pass_has_camera || side_pass) {
        return;
    }
    // BB_CAMERA_FRAME_LOG=1 (diagnostics): the projection block of every G-buffer pass's camera, with
    // the GPU frame (one-frame anomalies: docs/Flicker_video_2026-10-17.ru.md).
    static const bool frame_log = bb_env("BB_CAMERA_FRAME_LOG") != nullptr;
    if (frame_log) {
        std::string text = fmt::format("Camera frame {}:",
                                       BbStats::gpu_frames.load(std::memory_order_relaxed));
        for (int i = 48; i < 68; ++i) {
            text += fmt::format(" {:.6g}", data[i]);
        }
        std::printf("%s\n", text.c_str());
    }
    std::memcpy(pass_camera.view.data(), data + 8, 12 * sizeof(float));
    std::memcpy(pass_camera.inv_view.data(), data + 180, 12 * sizeof(float));
    // bbport: BB_CAMERA_INVERSE=own: the inverse of the view matrix itself instead of the one the
    // game stores beside it (A/B; they agree to float precision). BB_CAMERA_LOG prints the gap.
    static const bool own_inverse = [] {
        const char* env = bb_env("BB_CAMERA_INVERSE");
        return env && std::strcmp(env, "own") == 0;
    }();
    const auto computed_inverse = InverseAffine(pass_camera.view);
    float inverse_gap = 0.0f;
    for (int i = 0; i < 12; ++i) {
        inverse_gap = std::max(inverse_gap, std::abs(computed_inverse[i] - pass_camera.inv_view[i]));
    }
    const auto game_inverse = pass_camera.inv_view;
    if (own_inverse != BbToggle::Disabled(BbToggle::CameraOwnInverse)) {
        pass_camera.inv_view = computed_inverse;
    }
    // bbport: BB_CAMERA_LOG=1 prints the camera position every 100 ms (scripted tests of how far
    // the player moves in a given time at different frame rates).
    static const bool camera_log = bb_env("BB_CAMERA_LOG") != nullptr;
    if (camera_log) {
        using Clock = std::chrono::steady_clock;
        static const auto start = Clock::now();
        static auto next = start;
        if (const auto now = Clock::now(); now >= next) {
            next = now + std::chrono::milliseconds(100);
            std::printf("Camera: %.3f s at %.3f %.3f %.3f (inverse of view: %.3f %.3f %.3f, largest "
                        "difference %.4f) forward %.4f %.4f %.4f\n",
                        std::chrono::duration<double>(now - start).count(), game_inverse[3],
                        game_inverse[7], game_inverse[11], computed_inverse[3], computed_inverse[7],
                        computed_inverse[11], inverse_gap, game_inverse[2], game_inverse[6], game_inverse[10]);
        }
    }
    // bbport: the projection as the motion shaders use it: ndc +y down the screen. 0.2 assumed the
    // viewport flips y (ndc +y up, as at Yahar'gul: yscale -540), 0.3 that it does not; the
    // viewport of the frame's G-buffer pass decides (BB_CAMERA_Y=up/down forces one, for tests).
    static const float forced_y = [] {
        const char* env = bb_env("BB_CAMERA_Y");
        return !env ? 0.0f : std::strcmp(env, "up") == 0 ? -1.0f : std::strcmp(env, "down") == 0 ? 1.0f : 0.0f;
    }();
    const float y_sign = (forced_y != 0.0f ? forced_y : gbuffer_y_sign) *
                         (BbToggle::Disabled(BbToggle::CameraYFlip) ? -1.0f : 1.0f);
    pass_camera.proj = {data[52] * gbuffer_x_sign, data[57] * y_sign,
                    data[62], data[63]};
    {
        // bbport: the projection's y scale sign, printed when it changes (see the G-buffer
        // viewport line): which way view +y goes on the screen.
        static int last_sign = 0;
        const int sign = (data[57] < 0.0f ? -2 : 2) + (gbuffer_y_sign < 0.0f ? -1 : 1);
        if (sign != last_sign) {
            last_sign = sign;
            std::printf("Camera motion: projection x %.4f y %.4f z %.6f %.6f, G-buffer viewport y "
                        "%s: screen y follows view %s\n",
                        data[52], data[57], data[62], data[63],
                        gbuffer_y_sign < 0.0f ? "flipped" : "not flipped",
                        pass_camera.proj[1] < 0.0f ? "-y" : "+y");
        }
    }
    pass_camera.valid = pass_camera.proj[0] != 0.0f && pass_camera.proj[1] != 0.0f;
    const std::array<u32, 2> size{u32(data[4]), u32(data[5])};
    if (size != render_size) {
        std::printf("Camera motion: scene render size %ux%u\n", size[0], size[1]);
        render_size = size;
    }
    pass_has_camera = true;
    frame_has_camera = true;
    if (frame_gbuffer_passes <= pass_positions.size() && frame_gbuffer_passes > 0) {
        // World position of this pass's camera (diagnostics: frames with several passes).
        const auto& v = pass_camera.view;
        pass_positions[frame_gbuffer_passes - 1] = {
            -(v[0] * v[3] + v[4] * v[7] + v[8] * v[11]),
            -(v[1] * v[3] + v[5] * v[7] + v[9] * v[11]),
            -(v[2] * v[3] + v[6] * v[7] + v[10] * v[11])};
    }
}

void CameraMotion::OnGBufferPass(VideoCore::ImageId depth, float x_sign, float y_sign) {
    if (depth == depth_id) {
        side_pass = false; // the scene's pass again (after a smaller one)
    } else {
        // Another depth target: another G-buffer pass, with its own camera. One smaller than the
        // frame's pass so far is a side view (the sewers' water reflection, 320x200 after the
        // 640x400 scene on the Deck): the scene's depth and camera stay. Taking the last pass
        // gave the upscaler the reflection's camera and depth, and the reactive mask its color.
        const auto& image = texture_cache.GetImage(depth);
        const u64 area = u64(image.info.size.width) * image.info.size.height;
        ++frame_gbuffer_passes;
        if (depth_id && area < frame_depth_area) {
            side_pass = true;
            return;
        }
        depth_id = depth;
        frame_depth_area = area;
        side_pass = false;
        pass_has_camera = false;
    }
    gbuffer_x_sign = x_sign;
    gbuffer_y_sign = y_sign;
}

void CameraMotion::CommitFrameCamera() {
    if (committed || !pass_has_camera) {
        return;
    }
    previous = current;
    current = pass_camera;
    committed = true;
    // A cut (a cutscene's next shot): the upscaler drops its history on this frame (FSR guides,
    // "Camera jump cuts"). Based on CharlExMachina/pera-bloodborne@b5d7ae51 by Carlos Eduardo
    // Pérez Villanueva (GPL-2.0-or-later).
    static const std::array<float, 2> cut_at = [] {
        std::array<float, 2> at{2.0f, 45.0f};
        if (const char* env = bb_env("BB_CAMERA_CUT")) {
            if (std::sscanf(env, "%f,%f", &at[0], &at[1]) < 1 || at[0] <= 0.0f) at = {};
        }
        return at;
    }();
    cut = false;
    if (previous.valid && current.valid && cut_at[0] > 0.0f) {
        const auto step = Motion::MeasureCameraStep(previous.inv_view, current.inv_view);
        cut = Motion::IsCameraCut(step, cut_at[0], cut_at[1]);
        static u64 cuts = 0;
        if (cut && (++cuts <= 3 || (cuts & (cuts - 1)) == 0)) {
            std::printf("Camera motion: camera cut (moved %.2f, turned %.1f degrees), upscaler "
                        "history reset (%llu so far)\n",
                        step.moved, step.turned, static_cast<unsigned long long>(cuts));
        }
    }
    // BB_CAMLOG=1 (diagnostics, #325): the camera's yaw from the view matrix, when it changes.
    static const bool camlog = bb_env("BB_CAMLOG") != nullptr;
    if (camlog && current.valid) {
        // The view's third row is the camera's back axis in world space.
        const float yaw = std::atan2(current.view[8], current.view[10]);
        static float last = 0.0f;
        if (yaw != last) {
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
            std::printf("Camlog %lld %.5f\n", (long long)us, yaw);
            last = yaw;
        }
    }
}

void CameraMotion::OnDisplayPass(VideoCore::ImageId frame) {
    CommitFrameCamera();
    if (debug_overlay && frame && depth_id && current.valid && previous.valid) {
        Overlay(frame);
    }
    if (frame_gbuffer_passes > 1) {
        static auto next = std::chrono::steady_clock::now();
        if (const auto now = std::chrono::steady_clock::now(); now >= next) {
            next = now + std::chrono::seconds(2);
            std::printf("Camera motion: %u G-buffer passes this frame, cameras at", frame_gbuffer_passes);
            for (u32 i = 0; i < std::min<u32>(frame_gbuffer_passes, pass_positions.size()); ++i) {
                std::printf(" (%.2f %.2f %.2f)", pass_positions[i][0], pass_positions[i][1],
                            pass_positions[i][2]);
            }
            std::printf("; the largest pass's camera goes with its depth\n");
        }
    }
    if (!frame_has_camera) InvalidateHistory();
    frame_has_camera = false;
    pass_has_camera = false;
    committed = false;
    cut = false;
    frame_gbuffer_passes = 0;
    depth_id = {};
    frame_depth_area = 0;
    side_pass = false;
}

void CameraMotion::Overlay(VideoCore::ImageId frame) {
    auto& depth = texture_cache.GetImage(depth_id);
    auto& color = texture_cache.GetImage(frame);
    if (color.info.pixel_format == vk::Format::eR8G8B8A8Unorm &&
        color.info.size.width == depth.info.size.width &&
        color.info.size.height == depth.info.size.height) {
        runtime.UpgradeUsage(&color, "camera motion overlay"); // bbport (macOS): written as storage
    }
    const auto depth_format = depth.info.pixel_format;
    if ((depth_format != vk::Format::eD32Sfloat && depth_format != vk::Format::eD32SfloatS8Uint) ||
        color.info.pixel_format != vk::Format::eR8G8B8A8Unorm ||
        !(color.usage_flags & vk::ImageUsageFlagBits::eStorage) ||
        color.info.size.width != depth.info.size.width ||
        color.info.size.height != depth.info.size.height) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::printf("Camera motion: overlay skipped (depth %s, frame %s %ux%u)\n",
                        vk::to_string(depth_format).c_str(),
                        vk::to_string(color.info.pixel_format).c_str(), color.info.size.width,
                        color.info.size.height);
        }
        return;
    }
    const auto device = instance.GetDevice();
    const auto depth_view = Check(device.createImageView({
        .image = vk::Image(depth.backing->image),
        .viewType = vk::ImageViewType::e2D,
        .format = depth_format,
        .subresourceRange = {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1},
    }));
    const auto color_view = Check(device.createImageView({
        .image = vk::Image(color.backing->image),
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR8G8B8A8Unorm,
        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    }));

    scheduler.EndRendering();
    runtime.Transit(&depth, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead);
    runtime.Transit(&color, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader,
                    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    runtime.FlushBarriers();

    const PushConstants push{
        .reproject = Multiply(previous.view, current.inv_view),
        .proj = current.proj,
        .prev_proj = previous.proj,
        .size = {float(color.info.size.width), float(color.info.size.height)},
        .jitter = jitter,
        .previous_jitter = previous_jitter,
        .mode = BbToggle::Disabled(1u << 20)   ? 1u
                : BbToggle::Disabled(1u << 21) ? 2u
                : BbToggle::Disabled(1u << 22) ? 3u
                : BbToggle::Disabled(1u << 23) ? 4u
                                               : 0u,
    };
    static u32 log_counter = 0;
    if (++log_counter % 200 == 0) {
        const auto& m = push.reproject;
        std::printf("Camera motion: proj %g %g %g %g prev %g %g %g %g\n"
                    "  view  %8.4f %8.4f %8.4f %9.3f | %8.4f %8.4f %8.4f %9.3f | %8.4f %8.4f %8.4f %9.3f\n"
                    "  reproj %8.4f %8.4f %8.4f %9.4f | %8.4f %8.4f %8.4f %9.4f | %8.4f %8.4f %8.4f %9.4f\n"
                    "  depth %s %ux%u, frame %ux%u\n",
                    push.proj[0], push.proj[1], push.proj[2], push.proj[3], push.prev_proj[0],
                    push.prev_proj[1], push.prev_proj[2], push.prev_proj[3], current.view[0],
                    current.view[1], current.view[2], current.view[3], current.view[4],
                    current.view[5], current.view[6], current.view[7], current.view[8],
                    current.view[9], current.view[10], current.view[11], m[0], m[1], m[2], m[3],
                    m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11],
                    vk::to_string(depth_format).c_str(), depth.info.size.width,
                    depth.info.size.height, color.info.size.width, color.info.size.height);
    }
    const vk::DescriptorImageInfo depth_info{.imageView = depth_view,
                                             .imageLayout = vk::ImageLayout::eGeneral};
    const vk::DescriptorImageInfo color_info{.imageView = color_view,
                                             .imageLayout = vk::ImageLayout::eGeneral};
    const auto& prev_frame = *frames[frame_index ^ 1];
    const auto& next_frame = *frames[frame_index];
    frame_index ^= 1;
    const vk::DescriptorBufferInfo prev_info{prev_frame.Handle(), 0, prev_frame.SizeBytes()};
    const vk::DescriptorBufferInfo next_info{next_frame.Handle(), 0, next_frame.SizeBytes()};
    const std::array<vk::WriteDescriptorSet, 4> writes = {{
        {.dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = vk::DescriptorType::eSampledImage,
         .pImageInfo = &depth_info},
        {.dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = vk::DescriptorType::eStorageImage,
         .pImageInfo = &color_info},
        {.dstBinding = 2,
         .descriptorCount = 1,
         .descriptorType = vk::DescriptorType::eStorageBuffer,
         .pBufferInfo = &prev_info},
        {.dstBinding = 3,
         .descriptorCount = 1,
         .descriptorType = vk::DescriptorType::eStorageBuffer,
         .pBufferInfo = &next_info},
    }};
    const auto cmdbuf = scheduler.CommandBuffer();
    const Breadcrumbs::Scope crumb{cmdbuf, scheduler.CrumbStream(), "motion overlay"};
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *overlay_pipeline);
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipeline_layout, 0, writes);
    cmdbuf.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push),
                         &push);
    // The previous frame buffer was written by the last dispatch.
    const vk::MemoryBarrier2 frame_barrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
    };
    cmdbuf.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &frame_barrier});
    cmdbuf.dispatch((color.info.size.width + 7) / 8, (color.info.size.height + 7) / 8, 1);

    scheduler.DeferOperation([device, depth_view, color_view] {
        device.destroyImageView(depth_view);
        device.destroyImageView(color_view);
    });
}

} // namespace Vulkan
