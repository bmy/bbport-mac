// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2: BB_SHADER_V2=verify, the per-draw comparison of the v2 module pair with
// the old pipeline (render/shader_v2_verify.h holds the scratch targets and the comparison).
//
// The draw is recorded twice into two cleared scratch colour targets of the same format and
// extent: once with the pipeline the draw would have used without v2 (the same pipeline key with
// the old modules) and once with the bound v2 pair. There is no depth attachment and no depth
// copy: both draws test nothing and shade the same fragments, so the comparison is of the shaders
// alone (a pixel either shader does not cover is written by neither). Both passes clear to zero,
// so blending sees the same destination in both. The results are copied to host memory and
// compared on the CPU after Scheduler::Finish.
//
// bine keeps the collected bindings in DrawBindingContext objects; here they live in Rasterizer
// members (draw_bindings.set_writes, draw_bindings.image_infos, draw_bindings.buffer_infos, draw_bindings.push_data, draw_bindings.vertex_binds, draw_bindings.index_bind), and each
// scratch BindResources overwrites them. The real draw's are saved before the passes and restored
// after them; its vertex and index binds (recorded before this point, in the command buffer the
// finish retires) are recorded again into the new one.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>

#include "render/raster_internal.h"
#include "render/shader_v2.h"
#include "render/shader_v2_verify.h"
#include "shim/bb_env.h"

namespace Vulkan {

void Rasterizer::VerifyV2Draw(const GraphicsPipeline* pipeline, const RenderState& state,
                              bool is_indexed, const VerifyDraw& draw) {
    static u64 skipped_feedback = 0, skipped_shape = 0, skipped_no_old = 0, skipped_format = 0;
    const auto skip = [](u64& counter, const char* why) {
        if (counter++ == 0) {
            std::printf("V2 verify: %s (this and further draws skipped)\n", why);
        }
    };
    if (v2_verify == nullptr) {
        return;
    }
    const auto& key = pipeline->GetGraphicsKey();
    if (std::popcount(key.mrt_mask) != 1 || state.num_color_attachments != 1 ||
        (key.mrt_mask & 1u) == 0) {
        skip(skipped_shape, "draws to more than one colour attachment are left to the real pass");
        return;
    }
    if (draw_bindings.attachment_feedback_loop) {
        skip(skipped_feedback, "a feedback loop (the target sampled by the draw) is not verified");
        return;
    }
    if (key.num_samples != 1 || state.num_layers != 1) {
        skip(skipped_shape, "multi-sample or layered targets are not verified");
        return;
    }
    if (!draw_bindings.cb_descs[0].first) {
        return;
    }
    const auto& view = texture_cache.FindRenderTarget(draw_bindings.cb_descs[0].first, draw_bindings.cb_descs[0].second);
    if (view.image_view.get() != state.color_attachments[0].image_view) {
        skip(skipped_shape, "redirected (upscaler) targets are not verified");
        return;
    }
    const vk::Format format = view.info.format;
    ShaderV2::ScratchPair* pair = v2_verify->Targets(format, state.width, state.height);
    if (pair == nullptr) {
        skip(skipped_format, "unsupported colour target format");
        return;
    }
    // The pipeline this draw would have used with BB_SHADER_V2=off. A selection that is still
    // being compiled returns null: the draw is verified on a later frame.
    ShaderV2::ForceOldSelection(true);
    const GraphicsPipeline* old = pipeline_cache.GetGraphicsPipeline(draw.params, nullptr,
                                                                     draw.indirect);
    ShaderV2::ForceOldSelection(false);
    if (old == nullptr || old->V2Stages() != 0 || old == pipeline) {
        skip(skipped_no_old, "the old pipeline of a v2 draw is not available yet");
        return;
    }
    static u64 compared_pairs = 0;
    if (compared_pairs++ == 0) {
        std::printf("V2 verify: first draw compared: %ux%u %s\n", state.width, state.height,
                    vk::to_string(format).c_str());
    }

    // The real pass (if one is open) is ended first: the scratch passes must not continue it,
    // and the finish below retires the command buffer the real vertex binds were recorded in.
    if (scheduler.IsRendering()) {
        scheduler.EndRendering();
    }
    runtime.FlushBarriers();
    // BB_SHADER_V2_VERIFY_CONTROL=1: the second scratch pass uses the old pipeline too. The
    // comparison must then report no differing pixels; anything else is a harness bug, not a
    // translator bug.
    static const bool control = [] {
        const char* value = bb_env("BB_SHADER_V2_VERIFY_CONTROL");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();

    // The real draw's bindings. BindResources fills the members for each scratch pass, so all
    // of them are saved here and put back before the real draw records its own state again.
    const Pipeline::DescriptorWrites saved_writes = draw_bindings.set_writes;
    const Shader::PushData saved_push_data = draw_bindings.push_data;
    const decltype(draw_bindings.image_infos) saved_image_infos = draw_bindings.image_infos;
    const decltype(draw_bindings.buffer_infos) saved_buffer_infos = draw_bindings.buffer_infos;
    // draw_bindings.set_writes of the real draw may point into this vector (v2 table bindings), and
    // BindResources clears it: the pointers must see the real draw's entries after restore.
    const decltype(draw_bindings.constant_table_infos) saved_constant_table_infos = draw_bindings.constant_table_infos;
    const DrawBindingContext::VertexBinds saved_vertex_binds = draw_bindings.vertex_binds;
    const DrawBindingContext::IndexBind saved_index_bind = draw_bindings.index_bind;
    // The scratch passes' barrier tracking ends with the passes: the scratch work is finished
    // before the real draw runs, and the real draw's entries (same resources) stay.
    //
    // bine's DrawBindingContext objects live on the stack, one per pass; here the lists are
    // Rasterizer members, and the real draw's entries (recorded before this point) plus two
    // scratch passes exceed the containers' capacity (NUM_BUFFERS). Each pass therefore starts
    // from an emptied set and pays the number of its own bindings only.
    const decltype(draw_bindings.bound_images) saved_bound_images = draw_bindings.bound_images;
    const decltype(draw_bindings.bound_buffers) saved_bound_buffers = draw_bindings.bound_buffers;
    // An image a scratch pass bound and the real draw did not keeps `binding.is_bound`
    // (ResetBindings only clears the ids still listed); clear those before dropping the list, or
    // the next draw into it takes the feedback-loop path. The real draw's own ids stay.
    const auto drop_scratch_bindings = [&] {
        for (const auto id : draw_bindings.bound_images) {
            if (std::ranges::find(saved_bound_images, id) == saved_bound_images.end()) {
                texture_cache.GetImage(id).binding = {};
            }
        }
        draw_bindings.bound_images.clear();
        draw_bindings.bound_buffers.clear();
    };
    const auto restore = [&] {
        draw_bindings.set_writes = saved_writes;
        draw_bindings.push_data = saved_push_data;
        draw_bindings.image_infos = saved_image_infos;
        draw_bindings.buffer_infos = saved_buffer_infos;
        draw_bindings.constant_table_infos = saved_constant_table_infos;
        draw_bindings.vertex_binds = saved_vertex_binds;
        draw_bindings.index_bind = saved_index_bind;
        drop_scratch_bindings();
        draw_bindings.bound_images = saved_bound_images;
        draw_bindings.bound_buffers = saved_bound_buffers;
    };

    // Recorded into the closures by value: the recording may run on another thread later.
    const VerifyDraw call = draw;
    const auto draw_command = [call, is_indexed](vk::CommandBuffer cmdbuf) {
        if (call.indirect) {
            if (is_indexed) {
                if (call.counts) {
                    cmdbuf.drawIndexedIndirectCount(call.args, call.args_offset, call.counts,
                                                    call.counts_offset, call.max_count,
                                                    call.stride);
                } else {
                    cmdbuf.drawIndexedIndirect(call.args, call.args_offset, call.max_count,
                                               call.stride);
                }
            } else if (call.counts) {
                cmdbuf.drawIndirectCount(call.args, call.args_offset, call.counts,
                                         call.counts_offset, call.max_count, call.stride);
            } else {
                cmdbuf.drawIndirect(call.args, call.args_offset, call.max_count, call.stride);
            }
            return;
        }
        if (is_indexed) {
            cmdbuf.drawIndexed(call.num_indices, call.num_instances, 0, s32(call.first_vertex),
                               call.first_instance);
        } else {
            cmdbuf.draw(call.num_indices, call.num_instances, call.first_vertex,
                        call.first_instance);
        }
    };

    const std::array<const GraphicsPipeline*, 2> pipes{old, control ? old : pipeline};
    bool prepared = true;
    for (u32 slot = 0; slot < u32(pipes.size()); ++slot) {
        // A clean binding set for this pass, like bine's per-pass DrawBindingContext.
        drop_scratch_bindings();
        const GraphicsPipeline* pipe = pipes[slot];
        // The same inputs the real draw resolved; BindResources does not resolve them again
        // (draw_inputs.pending is false by now), it only needs the saved binds to record.
        draw_bindings.vertex_binds = saved_vertex_binds;
        draw_bindings.index_bind = saved_index_bind;
        if (!BindResources(pipe)) {
            prepared = false;
            break;
        }
        ScaleToTarget(pipe);
        runtime.FlushBarriers();

        ShaderV2::ScratchTarget& target = pair->targets[slot];
        const vk::Image image = target.image;
        const vk::ImageLayout from = target.layout;
        scheduler.Record([image, from](vk::CommandBuffer cmdbuf) {
            const bool undefined = from == vk::ImageLayout::eUndefined;
            const vk::ImageMemoryBarrier2 to_color{
                .srcStageMask = undefined ? vk::PipelineStageFlagBits2::eNone
                                          : vk::PipelineStageFlagBits2::eAllCommands,
                .srcAccessMask = undefined ? vk::AccessFlagBits2::eNone
                                           : vk::AccessFlagBits2::eMemoryWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                .oldLayout = undefined ? vk::ImageLayout::eUndefined : from,
                .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
                .image = image,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
            };
            cmdbuf.pipelineBarrier2({.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &to_color});
        });
        target.layout = vk::ImageLayout::eColorAttachmentOptimal;
        RenderState scratch{};
        scratch.color_attachments[0] = {
            .image_view = target.view.get(),
            .image_layout = vk::ImageLayout::eColorAttachmentOptimal,
            .clear_value = {0, 0, 0, 0},
            .is_clear = 1,
        };
        scratch.width = state.width;
        scratch.height = state.height;
        scratch.num_layers = 1;
        scratch.num_color_attachments = 1;
        scheduler.BeginRendering(scratch);
        UpdateDynamicState(pipe, is_indexed);
        EmitVertexBuffers();
        if (is_indexed) {
            EmitIndexBuffer();
        }
        pipe->BindResources(draw_bindings.set_writes, draw_bindings.push_data, {draw_bindings.image_infos.data(), draw_bindings.image_infos.size()},
                            {draw_bindings.buffer_infos.data(), draw_bindings.buffer_infos.size()});
        scheduler.Record([pipe, draw_command](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipe->Handle());
            draw_command(cmdbuf);
        });
        scheduler.EndRendering();
    }

    if (prepared) {
        // The copies, then one wait: the comparison is of the finished GPU output.
        v2_verify->CopyPair(*pair);
        scheduler.Finish();
        const auto& ps = pipeline->GetStage(Shader::SwStage::Fragment);
        v2_verify->Compare(ps.pgm_hash, *pair);
    }

    // The real draw follows in a new command buffer: its pass, dynamic state, descriptor set and
    // push constants are recorded after this point again; the vertex and index binds must be.
    restore();
    scheduler.GetDynamicState().Invalidate();
    EmitVertexBuffers();
    if (is_indexed) {
        EmitIndexBuffer();
    }
}

} // namespace Vulkan
