// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: camera motion vectors for temporal upscaling (docs/upscaler.md). The scene constants
// give the camera of each frame; the previous one is kept here. BB_DEBUG_MOTION=1 blends the
// motion vectors as colors into the frame before it is copied to the display.

#pragma once

#include <array>
#include <vector>

#include "common/types.h"
#include "vulkan/vk_common.h"
#include "buffers/buffer.h"
#include "textures/image.h"

namespace VideoCore {
class TextureCache;
}

namespace Vulkan {

class Instance;
class Scheduler;
class Runtime;
class ObjectMotion;

class CameraMotion {
public:
    CameraMotion(const Instance& instance, Scheduler& scheduler,
                 VideoCore::TextureCache& texture_cache, Runtime& runtime);
    ~CameraMotion();
    void InvalidateHistory() { current.valid = previous.valid = false; }
    void SetObjectMotion(ObjectMotion* motion) noexcept {
        object_motion = motion;
    }
    /// This frame's object motion image (after RecordMotion), for the debug view; or null.
    vk::ImageView ObjectMotionView() const noexcept;
    vk::Image ObjectMotionImage(u32 width, u32 height) const noexcept;

    void SetJitter(std::array<float, 2> value) noexcept {
        previous_jitter = jitter;
        jitter = value;
    }

    [[nodiscard]] bool Enabled() const noexcept {
        return debug_overlay || for_upscaler;
    }

    /// Both cameras and the scene depth of the current frame are known.
    [[nodiscard]] bool Ready() const noexcept {
        return current.valid && previous.valid && depth_id;
    }
    /// This frame's camera jumped from the last one (a cut in a cutscene): the upscaler resets its
    /// history (FSR guides, "Camera jump cuts"). Known after RecordMotion.
    /// BB_CAMERA_CUT=<distance>,<degrees> sets the jump (2 view units, 45 degrees in one frame);
    /// BB_CAMERA_CUT=0 turns it off. Based on CharlExMachina/pera-bloodborne@b5d7ae51 by
    /// Carlos Eduardo Pérez Villanueva (GPL-2.0-or-later).
    [[nodiscard]] bool CameraCut() const noexcept {
        return cut;
    }
    [[nodiscard]] VideoCore::ImageId Depth() const noexcept {
        return depth_id;
    }
    /// The projection (x scale, y scale, z scale, z offset; ndc +y down) of this frame's G-buffer
    /// pass, before the frame's camera is committed; else the last frame's; or zeros (VBAO).
    [[nodiscard]] std::array<float, 4> SceneProjection() const noexcept {
        return pass_has_camera && pass_camera.valid ? pass_camera.proj
               : current.valid                       ? current.proj
                                                     : std::array<float, 4>{};
    }
    /// The world-to-view matrix (3x4 rows) going with SceneProjection, or zeros.
    [[nodiscard]] std::array<float, 12> SceneView() const noexcept {
        return pass_has_camera && pass_camera.valid ? pass_camera.view
               : current.valid                       ? current.view
                                                     : std::array<float, 12>{};
    }
    /// The render size in the scene constants (the game's viewport; its targets may be
    /// allocated larger, e.g. 1916x1080 for a 1916x1078 scene), or zero before the first camera.
    [[nodiscard]] std::array<u32, 2> RenderSize() const noexcept {
        return render_size;
    }
    /// Vertical field of view and near/far planes of the current camera.
    [[nodiscard]] float VerticalFov() const noexcept;
    [[nodiscard]] float Near() const noexcept;
    /// The camera in the world: its position and its right, up and forward axes (the view to
    /// world matrix's columns; forward the way it looks).
    void CameraVectors(float position[3], float up[3], float right[3], float forward[3]) const noexcept;
    // Current projection, previous projection, and row Z of previous-view * inverse-view.
    [[nodiscard]] std::array<std::array<float, 4>, 3> TaaDepthParameters() const noexcept;
    /// Frame generation (DLSS): row-vector matrices of D3D clip space (upscale/camera_matrices.h):
    /// the projection, current clip to previous clip, and back. False before two cameras.
    bool ClipTransforms(std::array<float, 16>& view_to_clip,
                        std::array<float, 16>& clip_to_prev_clip,
                        std::array<float, 16>& prev_clip_to_clip) const noexcept;
    /// bbport: the matrices and jitter of the motion of this frame, printed with an upscaler dump
    /// (BB_DUMP_TRIGGER) for offline checks of the vectors.
    void PrintState(int frame) const;

    /// Records the motion vector pass (Scheduler::Record): `depth_view` (depth aspect, General
    /// layout) into `motion_view` (RG16F storage, General), pixels, previous minus current.
    void RecordMotion(vk::ImageView depth_view, vk::ImageView motion_view, u32 width, u32 height);

    /// A bound constant buffer of 864 bytes: checks the scene constant signature.
    void OnConstants(const float* data);

    /// The G-buffer pass (5+ color targets): its depth is the scene depth.
    /// `x_sign`/`y_sign`: signs of the G-buffer pass's viewport x/y scale (window = ndc * scale +
    /// offset). The motion shaders take ndc as +y down the screen, so the projection's scales are
    /// multiplied by them: the game's viewport decides which way view +y goes, per frame.
    void OnGBufferPass(VideoCore::ImageId depth, float x_sign = 1.0f, float y_sign = 1.0f);

    /// The pass copying the finished frame (`frame`, the last target drawn) to the display: the
    /// frame's depth and camera are complete. Records the debug overlay, starts a new frame.
    void OnDisplayPass(VideoCore::ImageId frame);

private:
    struct Camera {
        std::array<float, 12> view{};     ///< world to view, 3x4 rows
        std::array<float, 12> inv_view{}; ///< view to world, 3x4 rows
        std::array<float, 4> proj{};      ///< x scale, y scale, z scale, z offset
        bool valid = false;
    };

    void Overlay(VideoCore::ImageId frame);

    const Instance& instance;
    Scheduler& scheduler;
    VideoCore::TextureCache& texture_cache;
    Runtime& runtime;
    bool debug_overlay = false;
    bool for_upscaler = false;
    vk::UniqueDescriptorSetLayout motion_desc_layout;
    vk::UniquePipelineLayout motion_pipeline_layout;
    vk::UniquePipeline motion_pipeline;

    ObjectMotion* object_motion = nullptr;
    Camera current, previous;
    bool frame_has_camera = false;
    /// bbport: the camera of the G-buffer pass in progress (OnConstants), committed as the frame's
    /// camera once per frame (CommitFrameCamera: the motion pass or the display pass).
    Camera pass_camera;
    bool pass_has_camera = false;
    bool committed = false;
    bool cut = false; ///< CameraCut
    u32 frame_gbuffer_passes = 0;
    std::array<std::array<float, 3>, 4> pass_positions{};
    void CommitFrameCamera();
    std::array<float, 2> jitter{}, previous_jitter{};
    std::array<u32, 2> render_size{};
    VideoCore::ImageId depth_id{};
    u64 frame_depth_area = 0; ///< bbport: width x height of depth_id (OnGBufferPass)
    bool side_pass = false;   ///< bbport: in a G-buffer pass smaller than the frame's (ignored)
    float gbuffer_x_sign = 1.0f; ///< bbport: signs of the G-buffer viewport scales (OnGBufferPass)
    float gbuffer_y_sign = 1.0f;

    vk::UniqueDescriptorSetLayout desc_layout;
    vk::UniquePipelineLayout pipeline_layout;
    vk::UniquePipeline overlay_pipeline;
    /// Debug: the last two finished frames (RGBA8 packed), for the reprojection check.
    std::unique_ptr<VideoCore::Buffer> frames[2];
    u32 frame_index = 0;
};

} // namespace Vulkan
