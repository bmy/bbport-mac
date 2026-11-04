// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 5: the shader interface. Vertex VGPR entry values are the fetch
// shader's attributes (location = the fetch attribute's semantic, the old backend's vertex input
// state) or the old prologue's vertex/instance ids; fragment VINTRP attributes are
// location = attribute and are smooth-interpolated vec4 inputs. EXP targets become gl_Position,
// gl_FragDepth or numbered color/parameter outputs.
#include <algorithm>

#include "shader/v2/spirv/spirv_builder.h"

namespace GcnV2::Spirv {

Sirit::Id Builder::VertexInputVar(u32 vgpr) {
    const u32 location = vgpr / 4;
    if (const auto it = vertex_inputs_.find(location); it != vertex_inputs_.end()) {
        return it->second;
    }
    const Sirit::Id type = Vec(T(Basic::F32), 4);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Input, type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::Input);
    module_.Name(var, "attribute_" + std::to_string(location));
    module_.Decorate(var, spv::Decoration::Location, location);
    vertex_inputs_.emplace(location, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::InterpInputVar(u32 attr) {
    if (const auto it = interp_inputs_.find(attr); it != interp_inputs_.end()) {
        return it->second;
    }
    const Sirit::Id type = Vec(T(Basic::F32), 4);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Input, type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::Input);
    module_.Name(var, "param_in_" + std::to_string(attr));
    module_.Decorate(var, spv::Decoration::Location, attr);
    interp_inputs_.emplace(attr, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::GlInVar() {
    if (gl_in_var_.value != 0) {
        return gl_in_var_;
    }
    // The previous stage hands the geometry program its vertices as the per-vertex block, not as
    // a bare vec4: Vulkan's gl_in is an array of gl_PerVertex, so the built-in position lives in
    // a struct member (the old backend declares the same block,
    // backend/spirv/spirv_emit_context.cpp).
    const Sirit::Id vec4 = Vec(T(Basic::F32), 4);
    const Sirit::Id per_vertex = module_.TypeStruct(std::span<const Sirit::Id>(&vec4, 1));
    module_.Name(per_vertex, "gl_PerVertex");
    module_.MemberDecorate(per_vertex, 0, spv::Decoration::BuiltIn,
                           static_cast<u32>(spv::BuiltIn::Position));
    const Sirit::Id array = module_.TypeArray(per_vertex, ConstU32(geometry_->input_vertices));
    gl_in_var_ = module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, array),
                                          spv::StorageClass::Input);
    module_.Name(gl_in_var_, "gl_in");
    AddInterface(gl_in_var_);
    return gl_in_var_;
}

Sirit::Id Builder::GeometryInputVar(u32 location) {
    if (const auto it = geometry_inputs_.find(location); it != geometry_inputs_.end()) {
        return it->second;
    }
    // One array element per input vertex, one vec4 per parameter, at the location the export
    // stage wrote it to (its output offset / 16 - 1).
    const Sirit::Id type =
        module_.TypeArray(Vec(T(Basic::F32), 4), ConstU32(geometry_->input_vertices));
    const Sirit::Id var =
        module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, type), spv::StorageClass::Input);
    module_.Name(var, "gs_in_param_" + std::to_string(location));
    module_.Decorate(var, spv::Decoration::Location, location);
    geometry_inputs_.emplace(location, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::GeometryInputComponent(u32 location, Sirit::Id vertex, u32 component) {
    // The geometry program's ES-ring reads name a component of an input parameter; the ring
    // address's per-vertex part is Vulkan's array index.
    const Sirit::Id array = GeometryInputVar(location);
    const Sirit::Id element = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, Vec(T(Basic::F32), 4)), array, vertex);
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, T(Basic::F32)), element, ConstU32(component));
    return NoteType(module_.OpBitcast(T(Basic::U32), module_.OpLoad(T(Basic::F32), pointer)),
                    T(Basic::U32));
}

Sirit::Id Builder::GeometryPosition(Sirit::Id vertex, u32 component) {
    const Sirit::Id array = GlInVar();
    const Sirit::Id element = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, Vec(T(Basic::F32), 4)), array, vertex, ConstU32(0));
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, T(Basic::F32)), element, ConstU32(component));
    return NoteType(module_.OpBitcast(T(Basic::U32), module_.OpLoad(T(Basic::F32), pointer)),
                    T(Basic::U32));
}

Sirit::Id Builder::VertexOutput(u32 location) {
    if (const auto it = vertex_outputs_.find(location); it != vertex_outputs_.end()) {
        return it->second;
    }
    const Sirit::Id type = Vec(T(Basic::F32), 4);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(var, "param_out_" + std::to_string(location));
    module_.Decorate(var, spv::Decoration::Location, location);
    vertex_outputs_.emplace(location, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::MrtOutput(u32 target) {
    if (const auto it = mrt_outputs_.find(target); it != mrt_outputs_.end()) {
        return it->second;
    }
    const Sirit::Id type = Vec(T(Basic::F32), 4);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    const Sirit::Id var = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(var, "mrt_" + std::to_string(target));
    module_.Decorate(var, spv::Decoration::Location, target);
    mrt_outputs_.emplace(target, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::PositionOutput() {
    if (position_output_.value != 0) {
        return position_output_;
    }
    const Sirit::Id type = Vec(T(Basic::F32), 4);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    position_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(position_output_, "gl_Position");
    module_.Decorate(position_output_, spv::Decoration::BuiltIn, spv::BuiltIn::Position);
    AddInterface(position_output_);
    return position_output_;
}

Sirit::Id Builder::DepthOutput() {
    if (depth_output_.value != 0) {
        return depth_output_;
    }
    const Sirit::Id type = T(Basic::F32);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    depth_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(depth_output_, "gl_FragDepth");
    module_.Decorate(depth_output_, spv::Decoration::BuiltIn, spv::BuiltIn::FragDepth);
    AddInterface(depth_output_);
    writes_depth_ = true;
    return depth_output_;
}

Sirit::Id Builder::PointSizeOutput() {
    if (point_size_output_.value != 0) {
        return point_size_output_;
    }
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, T(Basic::F32));
    point_size_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(point_size_output_, "gl_PointSize");
    module_.Decorate(point_size_output_, spv::Decoration::BuiltIn, spv::BuiltIn::PointSize);
    AddInterface(point_size_output_);
    return point_size_output_;
}

Sirit::Id Builder::LayerOutput() {
    if (layer_output_.value != 0) {
        return layer_output_;
    }
    // ShaderLayer/ShaderViewportIndex are SPIR-V 1.5; a 1.3 module for Vulkan 1.1 uses the
    // extension capability instead.
    module_.AddExtension("SPV_EXT_shader_viewport_index_layer");
    module_.AddCapability(spv::Capability::ShaderViewportIndexLayerEXT);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, T(Basic::U32));
    layer_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(layer_output_, "gl_Layer");
    module_.Decorate(layer_output_, spv::Decoration::BuiltIn, spv::BuiltIn::Layer);
    AddInterface(layer_output_);
    return layer_output_;
}

Sirit::Id Builder::ViewportIndexOutput() {
    if (viewport_index_output_.value != 0) {
        return viewport_index_output_;
    }
    module_.AddExtension("SPV_EXT_shader_viewport_index_layer");
    module_.AddCapability(spv::Capability::ShaderViewportIndexLayerEXT);
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, T(Basic::U32));
    viewport_index_output_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Output);
    module_.Name(viewport_index_output_, "gl_ViewportIndex");
    module_.Decorate(viewport_index_output_, spv::Decoration::BuiltIn,
                     spv::BuiltIn::ViewportIndex);
    AddInterface(viewport_index_output_);
    return viewport_index_output_;
}

Sirit::Id Builder::DistanceOutput(bool cull) {
    Sirit::Id& output = cull ? cull_distance_output_ : clip_distance_output_;
    if (output.value != 0) {
        return output;
    }
    module_.AddCapability(cull ? spv::Capability::CullDistance : spv::Capability::ClipDistance);
    const Sirit::Id type = module_.TypeArray(T(Basic::F32), ConstU32(MaxDistanceOutputs));
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, type);
    std::array<Sirit::Id, MaxDistanceOutputs> zeros;
    zeros.fill(ConstF32(0.0f));
    const Sirit::Id initializer = module_.ConstantComposite(type, zeros);
    output = module_.AddGlobalVariable(pointer, spv::StorageClass::Output, initializer);
    module_.Name(output, cull ? "gl_CullDistance" : "gl_ClipDistance");
    module_.Decorate(output, spv::Decoration::BuiltIn,
                     cull ? spv::BuiltIn::CullDistance : spv::BuiltIn::ClipDistance);
    AddInterface(output);
    return output;
}

void Builder::WriteComponent(Sirit::Id var, u32 component, Sirit::Id value) {
    const Sirit::Id pointer_type = Ptr(spv::StorageClass::Output, T(Basic::F32));
    const Sirit::Id pointer =
        module_.OpAccessChain(pointer_type, var, ConstU32(component));
    module_.OpStore(pointer, AsF32(value));
}

void Builder::WriteScalar(Sirit::Id var, Sirit::Id value) {
    module_.OpStore(var, AsF32(value));
}

void Builder::WriteIntScalar(Sirit::Id var, Sirit::Id value) {
    // The GCN export is a float-typed dword; gl_Layer/gl_ViewportIndex are integers.
    module_.OpStore(var, module_.OpBitcast(T(Basic::U32), AsF32(value)));
}

void Builder::WriteDistance(Sirit::Id var, u32 index, Sirit::Id value) {
    const Sirit::Id pointer = Ptr(spv::StorageClass::Output, T(Basic::F32));
    module_.OpStore(module_.OpAccessChain(pointer, var, ConstU32(index)), AsF32(value));
}

void Builder::AddInterface(Sirit::Id var) {
    for (const Sirit::Id existing : interfaces_) {
        if (existing.value == var.value) {
            return;
        }
    }
    interfaces_.push_back(var);
}

Sirit::Id Builder::SubgroupLane() {
    if (subgroup_lane_var_.value == 0) {
        module_.AddCapability(spv::Capability::GroupNonUniform);
        const Sirit::Id pointer = Ptr(spv::StorageClass::Input, T(Basic::U32));
        subgroup_lane_var_ = module_.AddGlobalVariable(pointer, spv::StorageClass::Input);
        module_.Name(subgroup_lane_var_, "subgroup_lane");
        module_.Decorate(subgroup_lane_var_, spv::Decoration::BuiltIn,
                         spv::BuiltIn::SubgroupLocalInvocationId);
        if (stage_ == Stage::Fragment) {
            // Integer fragment inputs need Flat; the decoration is invalid on a vertex input.
            module_.Decorate(subgroup_lane_var_, spv::Decoration::Flat);
        }
        AddInterface(subgroup_lane_var_);
    }
    return module_.OpLoad(T(Basic::U32), subgroup_lane_var_);
}

Sirit::Id Builder::ComputeBuiltin(spv::BuiltIn builtin, u32 component) {
    const u32 key = u32(builtin);
    Sirit::Id var{};
    if (const auto it = compute_inputs_.find(key); it != compute_inputs_.end()) {
        var = it->second;
    } else {
        const Sirit::Id type = Vec(T(Basic::U32), 3);
        const Sirit::Id pointer = Ptr(spv::StorageClass::Input, type);
        var = module_.AddGlobalVariable(pointer, spv::StorageClass::Input);
        module_.Name(var, builtin == spv::BuiltIn::WorkgroupId ? "workgroup_id"
                                                              : "local_invocation_id");
        module_.Decorate(var, spv::Decoration::BuiltIn, builtin);
        AddInterface(var);
        compute_inputs_.emplace(key, var);
    }
    return module_.OpCompositeExtract(T(Basic::U32), module_.OpLoad(Vec(T(Basic::U32), 3), var),
                                      component);
}

Sirit::Id Builder::VertexAttributeVar(const VertexInputAttribute& attribute) {
    if (const auto it = vertex_attribute_vars_.find(attribute.location);
        it != vertex_attribute_vars_.end()) {
        return it->second;
    }
    const Sirit::Id component =
        Gcn::GetNumberClass(attribute.number_format) == Gcn::NumberClass::Sint ? T(Basic::I32)
        : Gcn::GetNumberClass(attribute.number_format) == Gcn::NumberClass::Uint
            ? T(Basic::U32)
            : T(Basic::F32);
    const Sirit::Id type = Vec(component, 4);
    const Sirit::Id var =
        module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, type), spv::StorageClass::Input);
    module_.Name(var, "vs_in_attr" + std::to_string(attribute.location));
    module_.Decorate(var, spv::Decoration::Location, attribute.location);
    vertex_attribute_vars_.emplace(attribute.location, var);
    AddInterface(var);
    return var;
}

Sirit::Id Builder::VertexAttributeComponent(const VertexInputAttribute& attribute, u32 component) {
    const Sirit::Id var = VertexAttributeVar(attribute);
    const Sirit::Id component_type =
        Gcn::GetNumberClass(attribute.number_format) == Gcn::NumberClass::Sint ? T(Basic::I32)
        : Gcn::GetNumberClass(attribute.number_format) == Gcn::NumberClass::Uint
            ? T(Basic::U32)
            : T(Basic::F32);
    const Sirit::Id pointer = module_.OpAccessChain(
        Ptr(spv::StorageClass::Input, component_type), var, ConstU32(component));
    const Sirit::Id loaded = NoteType(module_.OpLoad(component_type, pointer), component_type);
    // The fetch shader converts the loaded value to float (the number conversion) before the
    // swizzle, exactly as EmitFetch (translate.cpp) does for every component.
    return ReadComponentConversion(loaded, attribute.number_conversion);
}

Sirit::Id Builder::VertexBuiltin(spv::BuiltIn builtin) {
    const u32 key = u32(builtin);
    Sirit::Id& var = vertex_builtin_vars_[key];
    if (var.value == 0) {
        if (builtin == spv::BuiltIn::BaseVertex || builtin == spv::BuiltIn::BaseInstance) {
            // Only a module that reads a draw parameter declares the capability: a device
            // without shaderDrawParameters (the feature is requested, not required) could not
            // create the pipeline of any vertex module otherwise, and a program that does not
            // use the builtin does not need it. The old backend declares it per load too.
            module_.AddExtension("SPV_KHR_shader_draw_parameters");
            module_.AddCapability(spv::Capability::DrawParameters);
        }
        var = module_.AddGlobalVariable(Ptr(spv::StorageClass::Input, T(Basic::U32)),
                                        spv::StorageClass::Input);
        if (builtin == spv::BuiltIn::VertexIndex) {
            module_.Name(var, "gl_VertexIndex");
        } else if (builtin == spv::BuiltIn::InstanceIndex) {
            module_.Name(var, "gl_InstanceIndex");
        } else if (builtin == spv::BuiltIn::BaseVertex) {
            module_.Name(var, "gl_BaseVertex");
        } else {
            module_.Name(var, "gl_BaseInstance");
        }
        module_.Decorate(var, spv::Decoration::BuiltIn, builtin);
        AddInterface(var);
    }
    return module_.OpLoad(T(Basic::U32), var);
}

Sirit::Id Builder::PushData() {
    if (push_data_var_.value == 0) {
        const Sirit::Id f32_type = T(Basic::F32);
        const Sirit::Id u32_type = T(Basic::U32);
        // The runtime's Shader::PushData: the viewport's offset and scale first, then the user
        // data (bytes 16..79, not read here), the buffer offsets (byte 80: Shader::NUM_BUFFERS
        // bytes, read as the ten dwords they are), then motion_param at byte 120. The old
        // backend declares the whole struct in its own layout; this block names the members a
        // v2 module reads, so its size stops at the last one (124 bytes of the range's 128).
        // Members are in offset order: a Block's offsets must increase.
        const Sirit::Id offsets = module_.TypeArray(u32_type, ConstU32(BufferOffsetDwords));
        // An array inside a Block needs an explicit layout element width for validation.
        module_.Decorate(offsets, spv::Decoration::ArrayStride, 4u);
        const std::array<Sirit::Id, 6> members{f32_type, f32_type, f32_type, f32_type, offsets,
                                               u32_type};
        const Sirit::Id block = module_.TypeStruct(std::span<const Sirit::Id>(members));
        module_.Decorate(block, spv::Decoration::Block);
        module_.Name(block, "PushData");
        for (u32 i = 0; i < 4; ++i) {
            module_.MemberDecorate(block, i, spv::Decoration::Offset, 4u * i);
        }
        module_.MemberDecorate(block, 4, spv::Decoration::Offset, 80u);
        module_.MemberDecorate(block, 5, spv::Decoration::Offset, 120u);
        push_data_var_ = module_.AddGlobalVariable(Ptr(spv::StorageClass::PushConstant, block),
                                                   spv::StorageClass::PushConstant);
        module_.Name(push_data_var_, "push_data");
        // Not in the entry point's interface: the module is SPIR-V 1.3, where only Input and
        // Output variables are listed (the old backend's 1.6 module lists this one).
    }
    return push_data_var_;
}

Sirit::Id Builder::ViewportPushValue(u32 index) {
    const Sirit::Id pointer = module_.OpAccessChain(Ptr(spv::StorageClass::PushConstant,
                                                        T(Basic::F32)),
                                                    PushData(), ConstU32(index));
    return module_.OpLoad(T(Basic::F32), pointer);
}

Sirit::Id Builder::MotionParam() {
    const Sirit::Id pointer = module_.OpAccessChain(Ptr(spv::StorageClass::PushConstant,
                                                        T(Basic::U32)),
                                                    PushData(), ConstU32(5));
    return module_.OpLoad(T(Basic::U32), pointer);
}

Sirit::Id Builder::BufferOffset(u32 slot) {
    // Shader::PushData::buf_offsets[slot]: the bytes below the storage alignment the descriptor
    // could not express (the binder binds aligned down, the old backend adds the rest here too).
    // The member is ten dwords; four byte offsets share one, so take the dword and shift.
    const Sirit::Id word = module_.OpAccessChain(Ptr(spv::StorageClass::PushConstant,
                                                     T(Basic::U32)),
                                                 PushData(), ConstU32(4u), ConstU32(slot / 4u));
    const Sirit::Id loaded = module_.OpLoad(T(Basic::U32), word);
    const Sirit::Id shift = ConstU32((slot % 4u) * 8u);
    return module_.OpBitFieldUExtract(T(Basic::U32), loaded, shift, ConstU32(8u));
}

void Builder::EmitUiEdgeStretch() {
    const Sirit::Id f32 = T(Basic::F32);
    const Sirit::Id u32 = T(Basic::U32);
    const Sirit::Id b1 = T(Basic::Bool);
    const Sirit::Id param = MotionParam();
    const Sirit::Id zero = ConstU32(0);
    const Sirit::Id on = module_.OpINotEqual(b1, param, zero);
    // The edges the game's screen has in the output, normalized: x in the high 16 bits, y in
    // bits 1..15; bit 0 says clip-space +y is the bottom.
    const Sirit::Id ex = module_.OpFMul(
        f32, module_.OpConvertUToF(f32, module_.OpShiftRightLogical(u32, param, ConstU32(16u))),
        ConstF32(1.0f / 65535.0f));
    const Sirit::Id ey = module_.OpFMul(
        f32,
        module_.OpConvertUToF(
            f32, module_.OpShiftRightLogical(
                     u32, module_.OpBitwiseAnd(u32, param, ConstU32(65534u)), ConstU32(1u))),
        ConstF32(1.0f / 32767.0f));
    const Sirit::Id y_down =
        module_.OpINotEqual(b1, module_.OpBitwiseAnd(u32, param, ConstU32(1u)), zero);
    const Sirit::Id vec4 = Vec(f32, 4);
    const Sirit::Id position = module_.OpLoad(vec4, PositionOutput());
    const Sirit::Id x = module_.OpCompositeExtract(f32, position, 0u);
    const Sirit::Id y = module_.OpCompositeExtract(f32, position, 1u);
    const Sirit::Id w = module_.OpFAbs(f32, module_.OpCompositeExtract(f32, position, 3u));
    // On the edge (within 0.002: a pixel of the 1080 lines, two of the 1920 columns) or past it.
    const auto out = [&](Sirit::Id v, Sirit::Id edge) {
        return module_.OpFOrdGreaterThanEqual(
            b1, module_.OpFAbs(f32, v),
            module_.OpFMul(f32, w, module_.OpFSub(f32, edge, ConstF32(0.002f))));
    };
    // On the edge only (up to two pixels past it: Scaleform's anti-aliasing fringe).
    const auto at = [&](Sirit::Id v, Sirit::Id edge) {
        return module_.OpLogicalAnd(
            b1, out(v, edge),
            module_.OpFOrdLessThanEqual(
                b1, module_.OpFAbs(f32, v),
                module_.OpFMul(f32, w, module_.OpFAdd(f32, edge, ConstF32(0.004f)))));
    };
    const Sirit::Id towards_bottom =
        module_.OpSelect(f32, y_down, y, module_.OpFNegate(f32, y));
    const Sirit::Id lower = module_.OpFOrdGreaterThan(
        b1, towards_bottom, module_.OpFMul(f32, w, ConstF32(0.4f)));
    const Sirit::Id corner = module_.OpLogicalAnd(b1, out(x, ex), out(y, ey));
    const Sirit::Id snap_x = module_.OpLogicalAnd(
        b1, on, module_.OpLogicalOr(b1, corner, module_.OpLogicalAnd(b1, lower, at(x, ex))));
    const Sirit::Id snap_y = module_.OpLogicalAnd(b1, on, corner);
    // v * |w| / |v|: the output's edge on v's side.
    const auto snap = [&](Sirit::Id v, Sirit::Id when) {
        return module_.OpSelect(
            f32, when,
            module_.OpFDiv(f32, module_.OpFMul(f32, v, w), module_.OpFAbs(f32, v)), v);
    };
    module_.OpStore(PositionOutput(), module_.OpCompositeInsert(
                                          vec4, snap(y, snap_y),
                                          module_.OpCompositeInsert(vec4, snap(x, snap_x),
                                                                    position, 0u),
                                          1u));
}

void Builder::EmitVertexEpilogue() {
    if (stage_ != Stage::Vertex || vertex_ == nullptr) {
        return;
    }
    const Sirit::Id f32 = T(Basic::F32);
    const Sirit::Id vec4 = Vec(f32, 4);
    // Depth first, then the window-to-clip conversion, as the old backend's EmitEpilogue
    // (emit_spirv_special.cpp): the second pass rewrites x and y only, so the order of the two
    // transforms does not change z, but keeping it identical rules out a difference.
    if (vertex_->depth_negative_one_to_one) {
        const Sirit::Id position = module_.OpLoad(vec4, PositionOutput());
        const Sirit::Id z = module_.OpCompositeExtract(f32, position, 2u);
        const Sirit::Id w = module_.OpCompositeExtract(f32, position, 3u);
        const Sirit::Id depth =
            module_.OpFMul(f32, module_.OpFAdd(f32, z, w), ConstF32(0.5f));
        module_.OpStore(PositionOutput(), module_.OpCompositeInsert(vec4, depth, position, 2u));
    }
    if (vertex_->clip_disabled) {
        const Sirit::Id position = module_.OpLoad(vec4, PositionOutput());
        const Sirit::Id x = module_.OpCompositeExtract(f32, position, 0u);
        const Sirit::Id y = module_.OpCompositeExtract(f32, position, 1u);
        const Sirit::Id z = module_.OpCompositeExtract(f32, position, 2u);
        const Sirit::Id w = module_.OpCompositeExtract(f32, position, 3u);
        const Sirit::Id xoffset = ViewportPushValue(0);
        const Sirit::Id yoffset = ViewportPushValue(1);
        const Sirit::Id xscale = ViewportPushValue(2);
        const Sirit::Id yscale = ViewportPushValue(3);
        // The viewport is the maximum the host allows, the window coordinates the program
        // writes are relative to it (the old frontend reads the same two profile limits).
        const Sirit::Id viewport_w =
            ConstF32(float(std::min<u32>(vertex_->max_viewport_width / 2, 8_KB)));
        const Sirit::Id viewport_h =
            ConstF32(float(std::min<u32>(vertex_->max_viewport_height / 2, 8_KB)));
        const Sirit::Id window_x =
            module_.OpFAdd(f32, module_.OpFMul(f32, x, xscale), xoffset);
        const Sirit::Id ndc_x =
            module_.OpFSub(f32, module_.OpFDiv(f32, window_x, viewport_w), ConstF32(1.0f));
        const Sirit::Id window_y =
            module_.OpFAdd(f32, module_.OpFMul(f32, y, yscale), yoffset);
        const Sirit::Id ndc_y =
            module_.OpFSub(f32, module_.OpFDiv(f32, window_y, viewport_h), ConstF32(1.0f));
        const Sirit::Id converted =
            module_.OpCompositeConstruct(vec4, std::array<Sirit::Id, 4>{ndc_x, ndc_y, z, w});
        module_.OpStore(PositionOutput(), converted);
    } else {
        // Any vertex shader can draw the UI; outside it motion_param is 0 and this is a no-op.
        EmitUiEdgeStretch();
    }
}

} // namespace GcnV2::Spirv
