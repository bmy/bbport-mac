# MAP — bbport (read this first)

Deeper docs: `docs/ARCHITECTURE.ru.md`, `docs/ENVIRONMENT.md`, `docs/TESTS.md`.

## Entry points
- `run.sh` / `run.py` — environment from `bbport.ini`/launcher, starts `out/bb-probe`.
- `src/probe.c:main` — loader: game image, libc/Fios2, patches, jump into game code.
- `gpu/shim/bbgpu.cpp:bbgpu_init` — libbbgpu entry; interface in `gpu/bbgpu.h`.
- `gpu/cp/command_processor.h` — `CommandProcessor::Run`, PM4 queue.
- Stage A — `gpu/render/raster_pipe.cpp`; stage B — `raster_bind.cpp`, `raster_textures.cpp`,
  `raster_targets.cpp`, `raster_state.cpp`; recorder — `scheduler.cpp`; present — `presenter.cpp`.

## Modules
- `src/` — C runtime HLE: memory, threads, files, audio/ATRAC9, pad, savedata, trophies, network;
  `runtime_memory/`, `runtime_pad/` are `#include`d parts, not separate TUs.
- `gpu/cp/` + `gpu/gcn/` — PM4 (decoder, graphics/compute, tasks, labels/fences), ISA/registers/sharps.
- `gpu/render/` — Rasterizer, stages A/B, pipeline cache, scheduler, presenter.
- `gpu/shader/` — shadPS4-derived GCN→SPIR-V translator (frontend → ir → backend/spirv).
  This tree has no `gpu/shader/v2/`.
- `gpu/buffers/` + `gpu/textures/` — buffer/texture caches, VRAM residency, readback, image registry,
  detiler, blitter.
- `gpu/layer/` + `gpu/memory/` — guest memory/VRAM mirrors, dirty pages, fault sites.
- `gpu/upscale/` + `gpu/vulkan/` + `gpu/platform/` — FSR/DLSS/TAA, Vulkan instance/swapchain/pools,
  HLE videoout/gnm/kernel.
- `gpu/shim/` — runtime glue, settings/overlay, guest memory, env.
- `gpu/games/` — Bloodborne profile/hooks; `gpu/bbnet20/` — online (libbbnet20, BBSC/THD).
- `scripts/` — image preparation, patches, env; `launcher/`, `packaging/` — launcher/packages;
  `tools/` — runs/dumps; `tests/` — tests.

## By topic
- CP/PM4: `gpu/cp/cp_pm4.h`, `cp_decoder.*`, `cp_graphics.cpp`, `cp_compute.cpp`, `cp_tasks.*`.
- Buffer cache: `buffers/buffer_cache.{h,cpp}`, `buffer_{residency,sync,readback,maintain,write_tracking}.cpp`.
- Texture cache: `textures/texture_cache*.cpp`, `image*.cpp`, `image_registry.h`, `detiler.cpp`, `blitter.cpp`.
- Pipeline cache: `render/pipeline_cache.{h,cpp}`, `pipeline_key.cpp`, `pipeline_store.cpp`, `blob_store.cpp`;
  precompilation — `pipeline_import.cpp`, `shader_rebuild.cpp`.
- Shader cache key: `shader/info.h` (`InfoPersistent`, `pgm_hash`), `shader/serialization.cpp`
  (fields/version), `render/pipeline_store.cpp` (file name `pgm_hash_perm`), `render/pipeline_key.cpp`
  (key from registers), `render/blob_store.h` (cache files).
- Translator: `shader/recompiler.cpp`, `frontend/`, `ir/`, `backend/spirv/`, `specialization.h`.
- Runtime/HLE: `src/runtime_*.c`, `src/runtime_memory/`, `src/runtime_pad/`.
- Game hooks: `gpu/games/bloodborne.cpp`, `gpu/games/bloodborne/hooks*.cpp`, `gpu/games/game_profile.{h,cpp}`;
  there is no per-game profile directory (`games/<name>/`) in this tree.
- Env: `gpu/shim/bb_env_vars.def` (the list), `gpu/shim/bb_env.h` (reads).
- Build/tests: `build.sh` (`--test`), `gpu/CMakeLists.txt`, `shell.nix`, `docs/TESTS.md`.

## Common tasks
- Add env: `BB_ENV(...)` in `gpu/shim/bb_env_vars.def`; read through `bb_env.h`; run
  `python3 scripts/env_vars.py --doc` (`docs/ENVIRONMENT.md`) and `--check` (`tests/test_env_vars.py`).
- New test: `tests/test_*.cpp` → `add_executable` in `gpu/CMakeLists.txt` + name in `gpu_tests[]`
  (`build.sh`); `tests/test_*.py` is picked up by unittest discover.
- Shader cache key/invalidation: `pipeline_key.cpp` + `shader/serialization.cpp`; names/version —
  `pipeline_store.cpp`, `blob_store.cpp`; then clear the cache and check precompilation.
- New draw/dispatch: `cp_graphics.cpp` → `raster_*.cpp` → `scheduler.cpp`; pipeline state —
  `pipeline_key.cpp`.
- Memory/fences: `buffers/buffer_sync.cpp`, `layer/`, `memory/`, `scheduler.cpp`.
- Textures/artifacts: `textures/texture_cache*.cpp`, `image*.cpp`, `detiler.cpp`, `upscale/`.
