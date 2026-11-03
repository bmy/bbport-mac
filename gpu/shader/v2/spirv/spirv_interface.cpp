// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport translator v2, step 5: the shader interface. Vertex VGPR entry values are generic
// attributes (location = vgpr / 4, component = vgpr % 4); fragment VINTRP attributes are
// location = attribute and are smooth-interpolated vec4 inputs. EXP targets become gl_Position,
// gl_FragDepth or numbered color/parameter outputs.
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

} // namespace GcnV2::Spirv
