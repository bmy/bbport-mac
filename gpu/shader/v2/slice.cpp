// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/slice.h"

namespace GcnV2::Slice {

namespace {

bool ContiguousMask(u32 mask) {
    // 0 is an export that writes nothing; otherwise the enabled bits must be 1, 3, 7 or 15 so
    // the generator's compacted source list is the ISA's fixed source per component.
    return mask == 0 || (mask & (mask + 1)) == 0;
}

bool HasVertexInputs(const Ir::Program& program) {
    for (const Ir::ValueInfo& value : program.values) {
        if (value.kind != Ir::ValueKind::Entry || value.var == Ir::NoVar) {
            continue;
        }
        if (Ir::VariableOf(value.var).kind == Ir::VarKind::Vgpr) {
            return true;
        }
    }
    return false;
}

} // namespace

bool ProgramCompatible(const Ir::Program& program, const Plan::Plan& plan, Spirv::Stage stage,
                       std::string& reason) {
    if (stage != Spirv::Stage::Vertex && stage != Spirv::Stage::Fragment) {
        reason = "stage";
        return false;
    }
    // Resources are the runtime binder's gate (render/shader_v2.cpp: BindablePlan): it accepts
    // the descriptor shapes it can rebuild from the user data and refuses the rest.
    if (program.memory_unsupported != 0) {
        reason = "memory_unsupported";
        return false;
    }
    if (stage == Spirv::Stage::Vertex && HasVertexInputs(program)) {
        reason = "vertex_inputs";
        return false;
    }
    for (const Ir::MemInfo& mem : program.mem) {
        switch (mem.kind) {
        case Ir::MemKind::Export:
            if (mem.exp_target >= 13 && mem.exp_target <= 15) {
                reason = "export_system";
                return false;
            }
            if ((mem.flags & Ir::MemCompr) != 0) {
                // A compressed system export has no modeled meaning. A compressed MRT export is
                // emitted as two unpacked 16-bit components per VGPR pair (EmitExport); its mask
                // names the VGPR pairs (bits 0 and 2), so the contiguous-mask rule below does not
                // apply.
                if (mem.exp_target >= 8) {
                    reason = "export_compr";
                    return false;
                }
                break;
            }
            if (mem.exp_target == 8 && (mem.exp_en & 0xE) != 0) {
                reason = "export_mrtz";
                return false;
            }
            if (!ContiguousMask(mem.exp_en)) {
                reason = "export_gap";
                return false;
            }
            break;
        case Ir::MemKind::Interp:
            // V_INTERP_P1_F32 (0) and V_INTERP_P2_F32 (1) are the two halves of one
            // interpolation; the emitter loads the whole input value for either (EmitInterp
            // ignores the partial sum), so P1's value is already final and P2's is too.
            // V_INTERP_MOV_F32 (2) reads a flat/default parameter register the module does not
            // model, so it stays refused.
            if (mem.interp_mode == 2) {
                reason = "interp_mode";
                return false;
            }
            break;
        default:
            break;
        }
    }
    reason.clear();
    return true;
}

} // namespace GcnV2::Slice
