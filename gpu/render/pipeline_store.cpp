// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: saving to and preloading from the pipeline cache on disk (pipeline_store.h).

#include <array>
#include "shim/bb_env.h"
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <unordered_set>

#include "common/hash.h"
#include "common/serdes.h"
#include "core/emulator_settings.h"
#include "render/blob_store.h"
#include "render/driver_pcache.h"
#include "render/pipeline_cache.h"
#include "render/pipeline_store.h"
#include "render/shader_capture.h"
#include "render/shader_v2.h"
#include "shader/info.h"
#include "shader/specialization.h"
#include "vulkan/instance.h"
#include "metal/vk_metal_shadow.h" // bbport (macOS): no-ops elsewhere

namespace Vulkan {

namespace {

BbCache::BlobStore& Store() {
    return BbCache::BlobStore::Instance();
}

std::string MetaName(u64 perm_hash) {
    return fmt::format("{:#018x}", perm_hash);
}

std::string BinaryName(u64 pgm_hash, size_t perm_idx) {
    return fmt::format("{:#018x}_{}", pgm_hash, perm_idx);
}

/// Pipeline entries: the version, graphics (0) or compute (1), the key, the support data.
template <typename Key, typename Support>
void SavePipeline(const Key& key, const Support& sdata, u32 is_compute, const std::string& name) {
    if (!Store().IsOpened()) {
        return;
    }
    Serialization::Archive ar{};
    Serialization::Writer writer{ar};
    writer.Write(PipelineStore::PipelineKeyVersion);
    writer.Write(is_compute);
    key.Serialize(ar);
    sdata.Serialize(ar);
    Store().Save(BbCache::BlobType::PipelineKey, name, ar.TakeOff());
}

/// A permutation's metadata. False when it is from another build, or a motion vertex shader:
/// those embed session-local buffer device addresses and are translated again.
bool LoadShaderMeta(Serialization::Archive& ar, Shader::Info& info,
                    Shader::StageSpecialization& spec, size_t& perm_idx) {
    Serialization::Reader reader{ar};
    u32 meta_version{}, binary_version{};
    reader.Read(meta_version);
    if (meta_version != PipelineStore::ShaderMetaVersion) {
        return false;
    }
    reader.Read(binary_version);
    if (binary_version != PipelineStore::ShaderBinaryVersion) {
        return false;
    }
    u64 perm_hash{};
    reader.Read(perm_hash);
    reader.Read(perm_idx);
    u64 motion_params{}, motion_positions{};
    reader.Read(motion_params);
    reader.Read(motion_positions);
    spec.Deserialize(ar);
    info.Deserialize(ar);
    // A motion vertex shader embeds the object motion buffers' addresses: kept when this session
    // has them at the same addresses (vk_object_motion.cpp replays them).
    return !(info.hw_stage == Shader::HwStage::Vertex && spec.runtime_info.hw.vs.motion_vectors) ||
           (motion_params == Shader::MotionVectors::params_address &&
            motion_positions == Shader::MotionVectors::positions_address && motion_params != 0);
}

} // namespace

namespace PipelineStore {

void SaveCompute(const ComputePipelineKey& key, const ComputePipeline::SerializationSupport& sdata) {
    SavePipeline(key, sdata, 1, fmt::format("c_{:#018x}", key.value));
}

void SaveGraphics(const GraphicsPipelineKey& key, u64 hash,
                  const GraphicsPipeline::SerializationSupport& sdata) {
    // A v2 entry names its modules on disk (ShaderV2ModuleKey); it is written like any other.
    SavePipeline(key, sdata, 0, fmt::format("g_{:#018x}", hash));
}

void SaveShaderMeta(const Shader::Info& info, const Shader::StageSpecialization& spec,
                    u64 perm_hash, size_t perm_idx) {
    if (!Store().IsOpened()) {
        return;
    }
    Serialization::Archive ar;
    Serialization::Writer writer{ar};
    writer.Write(ShaderMetaVersion);
    writer.Write(ShaderBinaryVersion);
    writer.Write(perm_hash);
    writer.Write(perm_idx);
    writer.Write(Shader::MotionVectors::params_address);
    writer.Write(Shader::MotionVectors::positions_address);
    spec.Serialize(ar);
    info.Serialize(ar);
    Store().Save(BbCache::BlobType::ShaderMeta, MetaName(perm_hash), ar.TakeOff());
}

void SaveShaderBinary(std::vector<u32>&& spv, u64 pgm_hash, size_t perm_idx) {
    if (!Store().IsOpened()) {
        return;
    }
    Store().Save(BbCache::BlobType::ShaderBinary, BinaryName(pgm_hash, perm_idx), std::move(spv));
}

void SaveShaderInput(std::vector<u8>&& input, u64 pgm_hash, size_t perm_idx) {
    if (!Store().IsOpened()) {
        return;
    }
    Store().Save(BbCache::BlobType::ShaderInput, BinaryName(pgm_hash, perm_idx), std::move(input));
}

void SaveShaderV2Module(const Shader::Info& info, u32 sw_stage, u64 stage_state,
                        std::vector<u32>&& spirv,
                        const std::vector<ShaderV2::DescriptorBinding>& descriptors,
                        const ShaderV2::FragmentInterface& interp) {
    if (!Store().IsOpened()) {
        return;
    }
    const u64 key = ShaderV2ModuleKey(ShaderV2::StageHash(info.pgm_hash, sw_stage, stage_state));
    Serialization::Archive ar;
    Serialization::Writer writer{ar};
    writer.Write(ShaderV2ModuleVersion);
    writer.Write(u64(info.pgm_hash));
    writer.Write(sw_stage);
    writer.Write(stage_state);
    writer.Write(interp.inputs);
    writer.Write(interp.locations.data(), interp.locations.size() * sizeof(u32));
    writer.Write(descriptors);
    writer.Write(spirv);
    Store().Save(BbCache::BlobType::ShaderV2Module, fmt::format("{:#018x}", key), ar.TakeOff());
}

bool ParseShaderV2Module(std::vector<u8>&& data, V2Module& module) {
    Serialization::Archive ar{std::move(data)};
    Serialization::Reader reader{ar};
    u32 version{};
    reader.Read(version);
    if (version != ShaderV2ModuleVersion) {
        return false; // another v2 build's: its key names a different module anyway
    }
    u64 pgm_hash{};
    u32 sw_stage{};
    u64 stage_state{};
    reader.Read(pgm_hash);
    reader.Read(sw_stage);
    reader.Read(stage_state);
    reader.Read(module.interp.inputs);
    reader.Read(module.interp.locations.data(), module.interp.locations.size() * sizeof(u32));
    reader.Read(module.descriptors);
    reader.Read(module.spirv);
    // SPIR-V starts with its magic number and a 5-word header; anything else is a damaged file.
    if (module.spirv.size() < 5 || module.spirv[0] != 0x07230203u) {
        throw Serialization::CorruptData{"damaged v2 SPIR-V in the shader cache"};
    }
    module.key = ShaderV2ModuleKey(ShaderV2::StageHash(pgm_hash, sw_stage, stage_state));
    return true;
}

} // namespace PipelineStore

void ComputePipelineKey::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer{ar}.Write(value);
}

bool ComputePipelineKey::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader{ar}.Read(value);
    return true;
}

void ComputePipeline::SerializationSupport::Serialize(Serialization::Archive&) const {}

bool ComputePipeline::SerializationSupport::Deserialize(Serialization::Archive&) {
    return true;
}

void GraphicsPipelineKey::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer{ar}.Write(this, sizeof(*this));
}

bool GraphicsPipelineKey::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader{ar}.Read(this, sizeof(*this));
    return true;
}

void GraphicsPipeline::SerializationSupport::Serialize(Serialization::Archive& ar) const {
    Serialization::Writer writer{ar};
    writer.Write(&vertex_attributes, sizeof(vertex_attributes));
    writer.Write(&vertex_bindings, sizeof(vertex_bindings));
    writer.Write(&divisors, sizeof(divisors));
    writer.Write(multisampling);
    writer.Write(tcs);
    writer.Write(tes);
    writer.Write(fragment);
    writer.Write(v2_backing.data(), sizeof(v2_backing));
}

bool GraphicsPipeline::SerializationSupport::Deserialize(Serialization::Archive& ar) {
    Serialization::Reader reader{ar};
    reader.Read(&vertex_attributes, sizeof(vertex_attributes));
    reader.Read(&vertex_bindings, sizeof(vertex_bindings));
    reader.Read(&divisors, sizeof(divisors));
    reader.Read(multisampling);
    reader.Read(tcs);
    reader.Read(tes);
    // The clip distance discard shader is stored since 2026-10-13; older entries end before it
    // (their pipelines are recreated without it, as they were before).
    if (!ar.IsEoS()) {
        reader.Read(fragment);
    }
    // Version 7: the old permutation behind each v2 stage.
    if (!ar.IsEoS()) {
        reader.Read(v2_backing.data(), sizeof(v2_backing));
    }
    return true;
}

bool PipelineCache::LoadPipelineStage(Serialization::Archive& ar, size_t stage,
                                      const Shader::StageSpecialization** spec_out) {
    auto program = std::make_unique<Program>();
    Shader::StageSpecialization spec{};
    spec.info = &program->info;
    size_t perm_idx{};
    if (!LoadShaderMeta(ar, program->info, spec, perm_idx)) {
        return false;
    }
    if (spec.fetch_shader_data) {
        sel.fetch_shader = spec.fetch_shader_data; // the vertex stage's (as when selected)
    }

    std::vector<u32> spv{};
    Store().Load(BbCache::BlobType::ShaderBinary, BinaryName(program->info.pgm_hash, perm_idx),
                 spv);
    // SPIR-V starts with its magic number and a 5-word header; anything else is a damaged file
    // (a crash or power loss while it was written) the driver must not see.
    if (spv.size() < 5 || spv[0] != 0x07230203u) {
        if (!spv.empty()) {
            throw Serialization::CorruptData{"damaged SPIR-V in the shader cache"};
        }
        return false;
    }
    // A module the driver rejects is a damaged entry (the cache is rebuilt), not a fatal error.
    const auto compile = [&] {
        auto [result, created] = instance.GetDevice().createShaderModule(
            {.codeSize = spv.size() * sizeof(u32), .pCode = spv.data()});
        if (result != vk::Result::eSuccess) {
            throw Serialization::CorruptData{"cached SPIR-V rejected by the driver"};
        }
        if (MetalShadow::Enabled()) { // bbport (macOS): docs/MACOS_METAL_RENDERER.md, stage 2
            MetalShadow::RegisterModule(created, spv);
        }
        return created;
    };

    vk::ShaderModule module{};
    auto [it_pgm, new_program] = program_cache.try_emplace(program->info.pgm_hash);
    if (new_program) {
        module = compile();
        it_pgm.value() = std::move(program);
    } else {
        auto& modules = it_pgm.value()->modules;
        const auto it = std::ranges::find(modules, spec, &Program::Module::spec);
        if (it == modules.end()) {
            module = compile();
        } else {
            // A permutation is valid only at its original index (its hash includes it): another
            // index means entries of more than one cache generation, so the pipeline is left to
            // compile at run time.
            const size_t idx = std::distance(modules.begin(), it);
            if (perm_idx != idx) {
                static u32 reported = 0; // old caches hold many: the first few tell the story
                if (reported++ < 3) LOG_WARNING(Render_Vulkan,
                            "Cached permutation {} of {}_{:x} conflicts with index {}, skipping "
                            "preload",
                            perm_idx, program->info.hw_stage, program->info.pgm_hash, idx);
                return false;
            }
            module = it->module;
        }
    }
    spec.info = &it_pgm.value()->info; // not the loaded program's temporary Info
    it_pgm.value()->InsertPermut(module, std::move(spec), perm_idx);
    if (spec_out) {
        // The specialization this key's stage resolves to; equal specializations share a module,
        // so the stored one describes the module whichever index it was first loaded at.
        *spec_out = &it_pgm.value()->modules[perm_idx].spec;
    }
    sel.infos[stage] = &it_pgm.value()->info;
    sel.modules[stage] = module;
    return true;
}

std::optional<size_t> PipelineCache::AdoptImportedPermutation(std::vector<u8>&& meta,
                                                              std::vector<u32>&& spv,
                                                              std::vector<u8>&& input) {
    Shader::Info info{};
    Shader::StageSpecialization spec{};
    spec.info = &info;
    size_t import_idx{};
    try {
        Serialization::Archive ar{std::move(meta)};
        if (!LoadShaderMeta(ar, info, spec, import_idx)) {
            return std::nullopt;
        }
    } catch (const std::exception&) {
        return std::nullopt;
    }
    const auto it = program_cache.find(info.pgm_hash);
    if (it == program_cache.end()) {
        return std::nullopt;
    }
    Program& program = *it.value();
    auto& modules = program.modules;
    if (const auto found = std::ranges::find(modules, spec, &Program::Module::spec);
        found != modules.end()) {
        return size_t(std::distance(modules.begin(), found));
    }
    if (spv.size() < 5 || spv[0] != 0x07230203u) {
        return std::nullopt;
    }
    auto [result, module] = instance.GetDevice().createShaderModule(
        {.codeSize = spv.size() * sizeof(u32), .pCode = spv.data()});
    if (result != vk::Result::eSuccess) {
        return std::nullopt;
    }
    if (MetalShadow::Enabled()) { // bbport (macOS): as the cache's own modules
        MetalShadow::RegisterModule(module, spv);
    }
    // As the game numbers a new permutation (GetProgram): the next index, saved under it.
    const size_t idx = modules.size();
    PipelineStore::SaveShaderMeta(info, spec, HashCombine(info.pgm_hash, idx), idx);
    PipelineStore::SaveShaderBinary(std::move(spv), info.pgm_hash, idx);
    if (!input.empty()) {
        // The record names the permutation it was made for; the adopted one has another index.
        BbShaderCapture::Input record;
        if (BbShaderCapture::ReadInput(input, record)) {
            record.perm_idx = idx;
            input = BbShaderCapture::WriteInput(record);
        }
        PipelineStore::SaveShaderInput(std::move(input), info.pgm_hash, idx);
    }
    spec.info = &program.info;
    program.InsertPermut(module, std::move(spec), idx);
    return idx;
}

bool PipelineCache::LoadComputePipeline(Serialization::Archive& ar) {
    sel.infos.fill(nullptr);
    sel.modules.fill(nullptr);
    compute_key.Deserialize(ar);
    ComputePipeline::SerializationSupport sdata{};
    sdata.Deserialize(ar);

    std::vector<u8> meta;
    Store().Load(BbCache::BlobType::ShaderMeta, MetaName(compute_key.value), meta);
    if (meta.empty()) {
        return false;
    }
    Serialization::Archive meta_ar{std::move(meta)};
    if (!LoadPipelineStage(meta_ar, 0)) {
        return false;
    }
    // Built before it is inserted: a pipeline the driver rejects throws
    // (Serialization::CorruptData) and leaves no empty entry behind.
    auto pipeline =
        std::make_unique<ComputePipeline>(instance, scheduler, desc_heap, profile, *pipeline_cache,
                                          compute_key, *sel.infos[0], sel.modules[0], sdata, true);
    const auto [it, is_new] = compute_pipelines.try_emplace(compute_key);
    ASSERT(is_new);
    it.value() = std::move(pipeline);
    sel.infos.fill(nullptr);
    sel.modules.fill(nullptr);
    return true;
}

bool PipelineCache::LoadGraphicsPipeline(Serialization::Archive& ar, std::vector<PreloadJob>& jobs) {
    // An entry left half loaded must not lend its stages to this one.
    sel.infos.fill(nullptr);
    sel.modules.fill(nullptr);
    sel.v2_descriptors.fill(nullptr);
    sel.fetch_shader.reset();
    sel.graphics_key.Deserialize(ar);
    GraphicsPipeline::SerializationSupport sdata{};
    sdata.Deserialize(ar);
    // bbport: a pipeline with a geometry stage, cached while the driver had one, is skipped
    // (stale, not damaged) when it has none now: BB_GEOMETRY_SHADERS=0, or a branch on a driver
    // without geometry shaders. Building it there is invalid; the driver's rejection wiped the
    // whole cache.
#ifdef __APPLE__
    if (sel.graphics_key.stage_hashes[static_cast<u32>(Shader::SwStage::Geometry)] &&
        !instance.IsGeometryStageSupported()) {
        return false;
    }
#endif

    // A v2 pipeline is only usable when this run has the translator on and the modules loaded;
    // a run without it leaves the entry to the runs that have them (the cache holds both).
    if (sel.graphics_key.v2_stages != 0 && !ShaderV2::Enabled()) {
        return false;
    }

    for (u32 stage = 0; stage < MaxShaderStages; ++stage) {
        const u64 hash = sel.graphics_key.stage_hashes[stage];
        if (!hash) {
            continue;
        }
        if ((sel.graphics_key.v2_stages & (1u << stage)) != 0) {
            // The key names the v2 module; the stage's old permutation (v2_backing) is loaded
            // for the Program::info the rasterizer refreshes and reads every draw (fetch shader
            // attributes, special buffers). The old module loaded with it stays the fallback for
            // draws the pair gate refuses.
            const u64 backing = sdata.v2_backing[stage];
            if (!backing) {
                return false;
            }
            std::vector<u8> meta;
            Store().Load(BbCache::BlobType::ShaderMeta, MetaName(backing), meta);
            if (meta.empty()) {
                return false;
            }
            Serialization::Archive meta_ar{std::move(meta)};
            if (!LoadPipelineStage(meta_ar, stage)) {
                return false;
            }
            const V2ProgramModule* v2 = FindV2ModuleByKey(hash);
            if (v2 == nullptr) {
                return false; // its module is not in the cache: translated when drawn
            }
            sel.modules[stage] = v2->module;
            sel.v2_descriptors[stage] = &v2->descriptors;
            continue;
        }
        std::vector<u8> meta;
        Store().Load(BbCache::BlobType::ShaderMeta, MetaName(hash), meta);
        if (meta.empty()) {
            return false;
        }
        Serialization::Archive meta_ar{std::move(meta)};
        if (!LoadPipelineStage(meta_ar, stage)) {
            return false;
        }
    }
    // Created later, on several threads: the driver compiles them (seconds with a cold driver
    // cache, the first start after a driver or SPIR-V change).
    jobs.emplace_back(sel.graphics_key,
                      [this, key = sel.graphics_key, infos = sel.infos,
                       runtime_infos = sel.runtime_infos, fetch = sel.fetch_shader,
                       modules = sel.modules, v2_descriptors = sel.v2_descriptors,
                       sdata = std::move(sdata)]() mutable {
                          return std::make_unique<GraphicsPipeline>(
                              instance, scheduler, desc_heap, profile, key, *pipeline_cache,
                              infos, runtime_infos, fetch, modules, sdata, true, v2_descriptors);
                      });
    sel.infos.fill(nullptr);
    sel.modules.fill(nullptr);
    sel.v2_descriptors.fill(nullptr);
    sel.fetch_shader.reset();
    return true;
}


namespace {
/// The cache's header: a tag and the versions; the device profile follows.
constexpr std::array<u32, 4> CacheVersions{0x42425043u, PipelineStore::ShaderBinaryVersion,
                                           PipelineStore::ShaderMetaVersion,
                                           PipelineStore::PipelineKeyVersion};
constexpr size_t HeaderSize = sizeof(CacheVersions);
} // namespace

void PipelineCache::SaveProfile() {
    std::vector<u8> data(HeaderSize + sizeof(profile));
    std::memcpy(data.data(), CacheVersions.data(), HeaderSize);
    std::memcpy(data.data() + HeaderSize, &profile, sizeof(profile));
    Store().Save(BbCache::BlobType::ShaderProfile, "profile", std::move(data));
}

void PipelineCache::DropPreloaded() {
    // Modules of a damaged entry may sit in programs that later lookups would reuse: nothing
    // preloaded is kept.
    graphics_pipelines.clear();
    compute_pipelines.clear();
    ForgetRemembered();
    {
        std::unique_lock lk{v2_mutex};
        for (auto& [_, module] : v2_modules) {
            instance.GetDevice().destroyShaderModule(module.module);
        }
        v2_modules.clear();
        v2_checked.clear();
    }
    std::unordered_set<VkShaderModule> modules;
    for (const auto& [_, program] : program_cache) {
        if (!program) {
            continue;
        }
        for (const auto& permutation : program->modules) {
            if (permutation.module) {
                modules.insert(VkShaderModule(permutation.module));
            }
        }
    }
    for (const VkShaderModule module : modules) {
        instance.GetDevice().destroyShaderModule(vk::ShaderModule{module});
    }
    program_cache.clear();
}

void PipelineCache::WarmUp() {
    if (!EmulatorSettings.IsPipelineCacheEnabled()) {
        return;
    }
    const auto warm_start = std::chrono::steady_clock::now();
    Store().Open();
    const auto rebuild = [&] {
        Store().Clear();
        Store().FinishPreload();
        SaveProfile();
    };

    // Metadata and SPIR-V share permutation indices: blobs of another build next to this one's
    // could pair a valid metadata entry with another binary. The whole cache is rebuilt when the
    // versions or the device profile differ (or are missing: unknown compatibility). Before,
    // such a cache was only ignored and every later session compiled every shader again.
    std::vector<u8> header{};
    Store().Load(BbCache::BlobType::ShaderProfile, "profile", header);
    if (header.empty()) {
        rebuild();
        return;
    }
    bool compatible = header.size() == HeaderSize + sizeof(Shader::Profile) &&
                      std::memcmp(header.data(), CacheVersions.data(), HeaderSize) == 0;
    if (compatible) {
        Shader::Profile cached{};
        std::memcpy(&cached, header.data() + HeaderSize, sizeof(cached));
        compatible = cached == profile;
    }
    if (!compatible) {
        LOG_WARNING(Render,
                    "Pipeline cache isn't compatible with current compiler/system: rebuilding it");
        rebuild();
        return;
    }

    u32 num_pipelines = 0, num_total = 0, num_damaged = 0;
    // BB_SHADER_V2=on: the modules the pipeline keys name, before the keys themselves (a key
    // with v2_stages is only loaded when its modules are there).
    u32 num_v2_modules = 0;
    if (ShaderV2::Enabled()) {
        Store().ForEachBlob(BbCache::BlobType::ShaderV2Module, [&](std::vector<u8>&& data) {
            try {
                PipelineStore::V2Module loaded{};
                if (!PipelineStore::ParseShaderV2Module(std::move(data), loaded)) {
                    return;
                }
                {
                    std::shared_lock lk{v2_mutex};
                    if (v2_modules.contains(loaded.key)) {
                        return; // two files of one module: the first one wins
                    }
                }
                auto [result, module] = instance.GetDevice().createShaderModule(
                    {.codeSize = loaded.spirv.size() * sizeof(u32), .pCode = loaded.spirv.data()});
                if (result != vk::Result::eSuccess) {
                    throw Serialization::CorruptData{"cached v2 SPIR-V rejected by the driver"};
                }
                SetObjectName(instance.GetDevice(), module,
                              fmt::format("v2_{:#018x}", loaded.key));
                std::unique_lock lk{v2_mutex};
                v2_modules.emplace(loaded.key, V2ProgramModule{module,
                                                               std::move(loaded.descriptors),
                                                               loaded.interp});
                v2_checked.insert(loaded.key);
                ++num_v2_modules;
            } catch (const std::exception& e) {
                if (num_damaged++ == 0) {
                    LOG_WARNING(Render, "Pipeline cache: damaged entry ({})", e.what());
                }
            }
        });
        if (num_v2_modules != 0) {
            std::printf("Pipeline cache: %u v2 shader modules preloaded\n", num_v2_modules);
        }
    }
    std::vector<PreloadJob> jobs;
    Store().ForEachBlob(BbCache::BlobType::PipelineKey, [&](std::vector<u8>&& data) {
        ++num_total;
        // A damaged entry (cut short by a crash or a power loss, or rejected by the driver) used
        // to stop the game at every start until the cache was deleted by hand (issues #28, #38,
        // #39): it is counted and the cache rebuilt below.
        try {
            Serialization::Archive ar{std::move(data)};
            Serialization::Reader reader{ar};
            u32 version{}, is_compute{};
            reader.Read(version);
            if (version != PipelineStore::PipelineKeyVersion) {
                return;
            }
            reader.Read(is_compute);
            if (is_compute ? LoadComputePipeline(ar) : LoadGraphicsPipeline(ar, jobs)) {
                ++num_pipelines;
            }
        } catch (const std::exception& e) {
            if (num_damaged++ == 0) {
                LOG_WARNING(Render, "Pipeline cache: damaged entry ({})", e.what());
            }
            sel.infos.fill(nullptr);
            sel.modules.fill(nullptr);
            sel.fetch_shader.reset();
        }
    });

    // Every other cached permutation too: one in no pipeline (an object motion draw selects its
    // stages without motion first, then with it) was translated again at every start, and at
    // another index each time.
    u32 num_stages = 0;
    if (!num_damaged) {
        Store().ForEachBlob(BbCache::BlobType::ShaderMeta, [&](std::vector<u8>&& data) {
            try {
                Serialization::Archive ar{std::move(data)};
                num_stages += LoadPipelineStage(ar, 0) ? 1 : 0;
            } catch (const std::exception& e) {
                if (num_damaged++ == 0) {
                    LOG_WARNING(Render, "Pipeline cache: damaged entry ({})", e.what());
                }
            }
            sel.infos.fill(nullptr);
            sel.modules.fill(nullptr);
            sel.fetch_shader.reset();
        });
    }

    // The graphics pipelines: in the background (QueuePreloaded), or here on several threads (each
    // job only reads the programs above).
    static const bool background = !bb_env_off("BB_PRELOAD_BACKGROUND");
    if (!num_damaged && !jobs.empty() && background) {
        QueuePreloaded(jobs);
    } else if (!num_damaged && !jobs.empty()) {
        std::vector<std::unique_ptr<GraphicsPipeline>> made(jobs.size());
        std::atomic<size_t> next{0};
        std::atomic<u32> failed{0};
        const u32 threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
        const auto work = [&] {
            for (size_t i; (i = next.fetch_add(1)) < jobs.size();) {
                try {
                    made[i] = jobs[i].second();
                } catch (const std::exception&) {
                    failed.fetch_add(1);
                }
            }
        };
        std::vector<std::thread> pool;
        for (u32 t = 1; t < threads; ++t) {
            pool.emplace_back(work);
        }
        work();
        for (auto& thread : pool) {
            thread.join();
        }
        num_damaged += failed.load();
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (made[i]) {
                graphics_pipelines.try_emplace(jobs[i].first).first.value() = std::move(made[i]);
            }
        }
    }

    if (num_damaged) {
        LOG_WARNING(Render, "Pipeline cache: {} damaged entries, rebuilding it", num_damaged);
        DropPreloaded();
        rebuild();
        return;
    }
    std::printf("Pipeline cache: %u pipelines, %u shader permutations preloaded in %.0f ms%s\n",
                num_pipelines, num_stages,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - warm_start).count(),
                preload_total ? " (graphics pipelines created in the background)" : "");
    if (num_total > num_pipelines) {
        LOG_WARNING(Render, "{} stale pipelines were found. Consider re-generating the cache",
                    num_total - num_pipelines);
    }
    Store().FinishPreload();
}

void PipelineCache::Sync() {
    if (driver_pcache) {
        driver_pcache->SaveNow();
    }
    Store().Close();
}

} // namespace Vulkan
