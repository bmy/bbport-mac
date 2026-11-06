# After 0.7

Changes in the source tree since [0.7](https://github.com/deadinside28/bloodborne_pc/releases/tag/0.7), for the next release.

- **`upscaler=none`: level data no longer stuck in system memory**: the layer's copy budget,
  the mirror-free budget and the VRAM-retry wait now count presented frames instead of the
  display pass counter, which stood still without an upscaler: a level's data was promoted once
  per session and then read in place (20–25 FPS), and one out-of-VRAM mirror blocked new ones for
  the rest of the session. The deferred-copy line now reports this frame, not a running total.
- **Own shader translator v2 (opt-in, `BB_SHADER_V2=on`; off by default)**: the GPU library now
  carries the v2 GCN → SPIR-V chain (`gpu/shader/v2/`) and `BB_SHADER_V2=shadow`: every program
  the old path compiles is translated again by v2, checked with SPIRV-Tools and discarded, so the
  game still runs on the old translator. `BB_SHADER_V2=on` draws accepted vertex/fragment pairs
  and compute dispatches through the v2 modules; unset, the old path is unchanged. v2 needs a
  64-lane subgroup and `spirv-check` scans a game's shader archives without a GPU; the Windows
  cross-build, without SPIRV-Tools, reports modules unchecked.
- **End-of-pipe labels written by the CPU by default**: the 2026-11-02 A/B found no gain from
  GPU-written labels (PC within the 1 % run-to-run noise, Deck median +0.9 % in noise), and they
  are the suspected cause of the heap corruption in #32; the CPU now writes them after the GPU.
  `BB_GPU_LABELS=1` restores the GPU path (`BB_GPU_LABELS_PORTABLE=1` forces portable updates).
- **Buffer-cache guards** (from SrShadowy/bloodborne_pc `d390bb2` by SrShadowy): a zero-size
  binding no longer wraps `device_addr + size - 1` and reads past the arena page table; a binding
  over more than two 4 GiB pages or past the table logs (rate-limited) and takes the stream-buffer fallback
  instead of asserting. `EnsureResident` also accepts a null arena.
- **Frame-generation motion gate** (from SrShadowy/bloodborne_pc `a5bdf0c` by SrShadowy): motion
  vectors are selected with a spatial upscaler when frame generation is on, and a draw whose bone
  palette stays the same while its object moves (`Anchor::Moved`) counts as moving. The
  `vk_object_motion.cpp` hunk that removed the `object_motion`/`UpscalerOff` check was not taken.
- **Secondary shadow contexts** (from bloodborne-mac/bloodborne-runtime `e8e14a3` by Pablo Souza):
  a render context with an owner at +0x1b90 keeps dynamic shadows off; re-enabling them there left
  its GX worker without a shadow context.
- **Driver-rejected graphics pipelines** (from bloodborne-mac/bloodborne-runtime `332a775` by Pablo
  Souza): a failed `vkCreateGraphicsPipelines` logs (rate-limited) and its draws are skipped
  instead of asserting; the rejected key is not written to the pipeline store, so the next start
  does not reuse it. Cached entries the driver rejects still rebuild the cache.
- **SRT walker null tables** (from ayozetr/bloodborne_linux `4a001fa5` by ayozetr and
  nick24051998): a table pointer the game leaves null zeroes its subtree in the flattened buffer
  instead of faulting once per draw (2068 loads across 37 shaders in Ebrietas on the author's run).
- **Compute clear only on a matching format** (from godlyfast/bloodborne_pc `006fa719` by Tim):
  `IsComputeImageClear` no longer replaces the game's clear shader when the cached image was made
  in another format (the SSR mask after a load: R8G8B8A8Unorm written as R32Sfloat bits smeared
  the world). Unmapped formats run the shader too; experiment bit 262144 restores the old path
  (bit 512 is ShadowGpuWrites in the same number).
- **Clear shader whose target has no cached image** (#426): the format guard above only decides
  when the texture cache holds an image at the clear's target. A target it does not hold
  (`BB_DISPATCH_LOG`'s `NO-IMAGE`, the 15 MB clear after character creation on Windows/NVIDIA)
  has nothing to replace, and the game's clear shader still writes that memory in place: an
  explicit limitation, not a fix for the dispatch cost. `BB_IMAGE_CLEAR_LOG=1` now names such a
  target; the format guard keeps its check 7.
- **Two-page guest arena at start** (from GoncaloLobo0/bloodborne_pc_win `568c68b8` by
  Lobastico000): the 8 GiB arena over the guest base's first two 4 GiB pages is made in the
  constructor (arena memory model), so the common first straddling binding does not migrate
  one-page arenas mid-game.

- **Cloth, plants and effects at high frame rates** (from ayozetr's fork: `850c7869` and
  `a9f292a7` by ayozetr, ethan and nick24051998, GPL-2.0-or-later files, rewritten as hooks): the
  cloth's and plants' step is a steady time (it follows the frame's at most 5 % a frame and never
  exceeds 1/30 s), the cloth's damping is per second as at 60 FPS, and a frame's first Verlet step
  is time-corrected, so capes and dresses no longer flutter or get kicked by a stutter. The
  effects get whole 1/60 s steps from an accumulator instead of the measured frame time, and a
  frame without a whole step skips the update, so their particles no longer pile up above 60 FPS
  (Ebrietas' ground rumbling). Our stiffness-per-solve fix stays; the fork's bend-stiffness
  correction is not taken: both reduce the same effective cloth stiffness by about 30/fps (the
  inverse of the frame rate's ratio to 30 FPS), so applying both would scale it twice.
  `BB_CLOTH_TIME=0`, `BB_CLOTH_DAMPING=0` and `BB_EFFECT_TIME=0` restore the frame's time.
- **Online event without data**: the game's case 0 copied a string from an event's data without
  checking it and crashed on The Hunter's Dream after an `ss.info` timeout (guest 0x1eb56b7); an
  event with no data now takes the unknown-event path ("could not"). From ayozetr's fork
  `eec77ba2` by ayozetr and ethan (GPL-2.0-or-later); `BB_FIX_ONLINE_EVENT=0` turns it off.

- **Brazilian Portuguese launcher**: 85 strings the pt_BR translation was missing (PR #156 by
  AyrtonSanabio); the rest still falls back to English.
- **`BB_FAULT_WAIT=1`** (Linux): a fatal fault or a GPU-library assertion keeps the process
  alive, stopped in its handler; `bash tools/debug_attach.sh <pid>` attaches gdb and writes
  `logs/crash-<time>-<pid>.txt` with every thread's stack, the faulting thread's registers and
  the guest code around it (PR #165 by AndiMajore; docs/DEBUGGING.md).
- **Texture data kept through evictions** (from an outside audit of 0.7, two of the fixes as in
  ayozetr's fork): the collector wrote GPU-made images back with level 0 only (smaller levels came
  back stale); a GPU-written image whose neighbouring page the game wrote (MaybeCpuDirty) was
  freed unsaved, now its bytes are compared and the GPU's data written back when unchanged.
- **Freed heap pieces**: their Vulkan buffers and memory go once the GPU finished the commands
  recorded so far (only the 3 s timer before); Windows does not reset the pages of a piece that
  was committed again meanwhile; a GPU chunk made for a heap growth the runtime then refused is
  given back (it leaked).
- **Launcher translations**: the texture-quality strings in EN, PT_BR, ZH_CN and FR_FR (PR #394
  by Tobias Winkler) and the missing Simplified Chinese strings in both launchers (PR #389 by
  Qiming-Liu; closes #386).
- **Building from the public tree**: the FSR-Vulkan changes the port needs (`ffxVkShaderOverride`,
  `ffxVkJobMark`, the BB_FG_PROFILE line) are in `gpu/patches/fsr-vulkan/0003-...`, applied by
  `build.sh` like 0001 and 0002 (#404).
- **In-game Display page**: the row counts are per page now — Display fills the ControllSetting
  layout's seven Item_0_0 .. Item_6_0 slots (texture quality is the seventh), Effects keeps its
  six, and a row past the page's limit is refused (#398).
- **FPS limit with frame generation**: the limit counts the frames shown, so the game's pacer runs
  at limit/(generated + 1) with FSR 3.1, AMD and DLSS frame generation; below the game's 30 FPS
  floor the generated frames still add up (#396).
- **Integrated-GPU memory**: the guest-memory type is picked in one place now; an integrated GPU
  whose driver has no ordinary host-cached type (Intel Iris Xe) uses its DEVICE_LOCAL host-visible
  system memory instead of stopping with "no exportable cached system memory" (exit 23). The
  DMA-buf probe and the CPU-speed check take the same choice; `BB_GUEST_TYPE_DEVICE_LOCAL=1`
  forces it (#406).
- **Host-memory import on integrated GPUs** (#406, the two-pass fallback from Wooloomooloo2's
  comment): the host-pointer import takes the types that worked before first (host-visible, not
  DEVICE_LOCAL), and only when none is allowed does it take an integrated GPU's DEVICE_LOCAL
  host-visible type (ANV on Iris Xe and Arc makes every type DEVICE_LOCAL). Discrete GPUs keep the
  old choice; the fallback type is logged once.
- **Out of VRAM does not stop the game**: a refused device-local allocation is retried in system
  memory (slower); the texture collector evicts sooner for 30 s, copies to VRAM pause for a few
  seconds, and retired mirrors are freed on the recording thread. Only a second refusal, or a
  required resource with no fallback, stops. `BB_VRAM_FALLBACK=0` restores the old assertion;
  `BB_VRAM_ALLOC_LIMIT_MB` simulates a full card for testing (#407, #391).
- **Mirrors stay in VRAM**: layer mirrors are allocated with required DEVICE_LOCAL only; when there
  is no room they are retried after 30/60/120/240/300 frames while the draw reads the buffer in
  place, and a mirror found outside VRAM is written back in place and retired. Their size is
  capped by `BB_MIRROR_MAX_MB` (default a sixteenth of the VRAM budget, 128 MiB .. 2 GiB;
  0 disables). The 10 s `Layer memory` line and `Frame stats` count what was deferred or left in
  system memory (#407).
- **Driver memory budget**: VMA is created with `VK_EXT_memory_budget` when the driver offers it and
  the budget is refreshed once a frame (`vmaSetCurrentFrameIndex`), so its allocation checks use
  the driver's heap budget instead of an 80 % estimate.
- **Constant-ring dedup off on integrated GPUs**: with shared memory, comparing constants against
  the ring costs more than copying them again; `BB_RING_DEDUP=1` forces the old behaviour.
- **Wayland start**: the Vulkan loader is opened by soname (`libvulkan.so.1`), so a second loader
  pulled in by ffmpeg cannot take over `vkGetInstanceProcAddr`; a missing Wayland/X11 surface entry
  point now trips an assertion with a message instead of jumping to 0. This fixes the RIP=0 crash
  under native Wayland when two loaders are loaded (a stale `out/gpu` build had mixed them).
- **Movie audio thread**: the opening movie could hit the game's own `DLLightMutex` panic when its
  audio thread first ran after the player context was destroyed. `scePthreadCreate` and
  `scePthreadDetach` now wait (bounded by `BB_THREAD_DETACH_GRACE_US`, 50 ms default) until the new
  guest thread is about to run (#392).
- **Updates in their own folder**: `BB_UPDATE_DIR`, or `<game>-UPDATE`, `-update`, `-patch`,
  `-PATCH`, `-Patch` beside the game, overlays the base: every file is looked up in the update
  first, directories are merged, and the game's paths stay read-only. Preparation (`eboot.bin`,
  `sce_module`, `param.sfo`, `dvdroot_ps4`), `run.sh`/`run.py`, the launchers and trophy reading
  use the same rule; an update's `sce_sys` does not hide the base's trophies. The launchers have an
  "Update folder (optional)" field in all five languages (#397).
- **Exit to desktop after Exit Game**: the port's row now follows the game's Exit Game in the System
  tab (the title screen's too) instead of after Environment; Display and Effects stay after
  Environment (#388).
- **Launcher language**: the Windows launcher starts in English and then applies the saved choice
  or the Windows UI language, so no Russian is shown before the choice; the field is
  Game → Launcher language (#395).
- **Online from the Linux launcher**: turning online on keeps the game's online/offline choice
  (the Windows launcher already did); the skip patch opened the menu offline, so the player
  signed in to shadNet but never reached the game server and the bells did nothing (PR #414 by
  Alexander Dzhoganov).
- **Windows launcher menu language**: with no saved launcher language, the in-game menu follows
  the system locale instead of always starting in Russian; a saved choice still wins (PR #415 by
  Alexander Dzhoganov).
- **Co-op message tick**: the two-second re-apply of BBSC's 210 co-op texts no longer walks the
  game's message-table group list for every text. The groups of a category are read once and kept
  in host memory, the repository and the category header are still checked on every tick, and a
  language change re-reads them (#420).
- **Launcher on exit**: a clean game exit (code 0) closes the launcher; a crash leaves it open with
  the log (#399).
- **FSR 4.1.2 models from AMD's FSR SDK 2.4** (PR #411 by AndiMajore): the 4.1.2 upscaler DLL
  holds the INT8 RDNA2 and INT8 Lite providers itself. The launcher's *FSR 4.1.2 models* row and
  `BB_FSR412=1 tools/fsr4cap/build_assets.sh <DLL>` patch a copy of that DLL and record `navi2`/
  `lite` without the driver; a 4.1.x DLL with the driver's `amdxcffx64.dll` (Adrenalin 26.10.1+)
  still works. The recording's `provider:` version is written into each set's `version` file, and
  the log, FPS line and menu show "FSR 4.1.2" (older sets, by model). Models are still never in
  public packages: only the player's own build, `BB_PACKAGE_FSR411=1` for a personal AppImage.
  Closes #385 and the functional part of #408; docs/upscaler.md has the two build forms.
- **Replay playtests** (PR #400 by AndiMajore): a pad route recorded once (F9) runs as a
  reproducible test of a build — the game starts on a scratch copy of a frozen save, replays the
  route by itself, quits, and `tools/playtest.py` reports pass / fail / invalid from the log,
  per-frame stats, camera checkpoints and golden frame dumps (`record`, `run`, `eval`, `compare`,
  `report`, `ab`, `edit`, `remove`; `docs/PLAYTESTS.md`). The engine keeps the existing
  `BB_PAD_RECORD`/`BB_PAD_REPLAY` hand-started form and adds `BB_PAD_REPLAY_AUTOSTART` /
  `_DELAY_MS` (arm once the scene has loaded — two seconds over `BB_PAD_SCENE_DRAWS`),
  `BB_PAD_REPLAY_END=quit[:s]`, `BB_PAD_REPLAY_LOOP=N` and `BB_PAD_REPLAY_LEAD=keep`; a replay
  keeps the camera auto-rotation it was recorded with instead of following mouse look. An empty
  route finishes at once, so a synthetic start/stop run ends instead of hanging; the runner
  refuses an empty or unreadable route file (a typo must not "pass" without inputs). A test with
  no route is a valid stand run (the runner times and stops it). Routes can still
  drift after a change in timing or physics (3 of 4 runs at ~7 s with RT off in the author's
  test); the route's camera checkpoints mark such a run invalid, never passing it. The tools are
  Linux only (the engine switches work on Windows too, but nothing there runs a route for you).
- **Unsupported CPU**: `BB_SKIP_CPU_CHECK=1` now only skips the startup exit: the check still
  prints the missing BMI1/MOVBE/LZCNT (etc.), and SIGILL says the game's code needs Haswell/Ryzen
  and that the switch skips only the startup check (#393).
- **Batched PM4 register walk** (ported from bine): `BB_CP_FASTPATH` (default on) consumes a
  run of filler, NOP, `SET_*_REG` and index/instance packets in one pass, copies the register
  words through a small size switch, and marks the dirty and touched blocks once.
  `=0` restores the regular walk, `=verify` applies every packet both ways and reports the first
  difference. On the test PC the GPU thread's time fell 3.88 → 3.60 µs/draw (−7 %) in three
  pairs with 0 verify mismatches on Bloodborne; FPS moved by 1.2 % (within/at the run-to-run
  spread).
  `BB_SECTIONS=1` splits stage A into `A: parse`, `A: registers` and `A: dispatch`.
- **Pipeline memo and exact read ranges** (ported from bine): a draw whose registers still select
  what the previous one did gets its pipeline without rebuilding the key (each stage's program
  hash and specialization are still checked; `BB_PIPELINE_MEMO=0` off, `=2` checks), and a paged
  read waits for a barrier only after a guest write over its range
  (`BB_PAGED_READ_RANGES=0` restores the old rule). About 6 % FPS in the measured Bloodborne scene
  on the test PC, with 35–46 % of selections remembered; diagnostics `BB_PIPELINE_MEMO_WHY`,
  `BB_BARRIER_WHY` and `BB_DISPATCH_LOG=<hash>`.
- **Driver pipeline cache on disk** (ported from bine): the driver's `VkPipelineCache` is saved to
  `user/cache/<serial>/driver.pcache` and loaded at the next start. The Vulkan header's vendor,
  device and pipeline-cache UUID must match, and our own checksum covers a torn file; saving runs
  every 60 s on its own thread and on exit, through a temporary file and a rename. This matters
  most on NVIDIA, which has no other cross-session pipeline cache; RADV's Mesa cache already
  covers it. `BB_DRIVER_PCACHE=0` disables it, `BB_DRIVER_PCACHE_MAX_MB` (512) bounds the saved
  data. Queries of image format properties are cached too (an image of every guest surface asks
  the driver, which is slow).
- **Faster first start** (ported from bine): the shader recipes are translated by forked
  workers on every CPU instead of one process (`BB_IMPORT_THREADS`, `BB_IMPORT_PARALLEL=0` for
  the old path; Linux only, Windows keeps one process), a shader the game compiles while the
  import still runs is translated next, and `bb-probe --precompile` fills the cache before the
  game starts. The cache is merged faster while the game loads (16 ms a frame, 2 ms in the
  level). A permutation the game translated first is adopted under the game's own number, its
  saved input renumbered with it, and a request left by a finished import is cleared.

- **Layer render-target bytes in VRAM** (ported from `CharlExMachina/pera-bloodborne@d005b1e4` by
  Carlos Eduardo Pérez Villanueva): bytes lying whole in images the GPU wrote and nothing changed
  since count as known data, so a frame-sized buffer the game writes over the tail of a render
  target no longer resolves mixed and goes in place for good. A written mixed range is also
  demoted once before it goes dynamic. `BB_LAYER_IMAGE_BYTES=1` and
  `BB_LAYER_MIXED_SECOND_CHANCE=1` enable them (off until A/B).
- **FSR scene mip bias** (from `CharlExMachina/pera-bloodborne@e40711cd` by Carlos Eduardo Pérez
  Villanueva): `log2(render / output) - 1` for FSR 3.1, FSR 4 and FSR 4.1.1, Native AA included,
  as AMD's integration guides say; DLSS keeps the plain ratio, TAA, FSR 1 and no upscaler keep 0.
  `BB_SCENE_MIP_BIAS_OFFSET=<offset>` replaces the -1 (0 restores the previous bias).
- **Upscaler history reset on camera cuts** (from `CharlExMachina/pera-bloodborne@b5d7ae51` by
  Carlos Eduardo Pérez Villanueva): a camera move of more than 2 view units or a turn of more than
  45 degrees in one frame is a cut; the upscaler starts the next frame without history instead of
  blending the previous shot into it. `BB_CAMERA_CUT=<distance>,<degrees>`, `=0` off.
- **The press that closes the overlay stays out of the game** (from
  `bloodborne-mac/bloodborne-runtime@a4a82dc` by Pablo Souza): buttons held when the settings menu
  or the text dialog lets go of the input are masked until released, so Cross/Enter no longer
  reaches the game as a new press (the character's name field opened the keyboard again).
- **Round stick dead zone** (idea from `ayozetr/bloodborne_linux@a0f120f5` by ayozetr and Awaken;
  their repository is GPL-3.0, the code is not copied but reimplemented here): the stick's length,
  not each axis, is held to the dead zone and mapped from its edge keeping the direction.
  `BB_PAD_DEADZONE_RADIAL=0` restores the per-axis dead zone.
- **`bb-probe` CLI and shader recipe diagnostics** (from `SrShadowy/bloodborne_pc@49250fe` by
  SrShadowy): `--help`, the argument count of every command checked instead of falling through to
  the game path; a missing or corrupt `profile.bin` and a version mismatch are reported instead
  of a silent 0; shader archives are found in `dvdroot_ps4/shader`, `shader/` or the given folder
  itself and `eboot.bin` up to two levels up; `run.sh` also looks for `shader_recipes.bin` in
  `dist/`.

## Русский

- **`upscaler=none`: данные уровня больше не застревают в системной памяти**: бюджет копий
  слоя, бюджет освобождения зеркал и пауза повтора при нехватке VRAM теперь считаются по
  представленным кадрам, а не по счётчику display pass, который без апскейлера стоял: данные
  уровня копировались в VRAM один раз за сессию и дальше читались на месте (20–25 FPS), а одна
  неудача с зеркалом блокировала новые до конца сессии. Строка об отложенных копиях теперь
  показывает текущий кадр, а не накопленный итог.
- **Собственный транслятор шейдеров v2 (opt-in, `BB_SHADER_V2=on`; по умолчанию выключен)**: в
  GPU-библиотеке появилась цепочка v2 GCN → SPIR-V (`gpu/shader/v2/`) и `BB_SHADER_V2=shadow`:
  каждая программа, которую компилирует старый путь, ещё раз переводится v2, проверяется
  SPIRV-Tools и выбрасывается — игра по-прежнему идёт на старом трансляторе. `BB_SHADER_V2=on`
  рисует принятые пары vertex/fragment и compute-диспетчи через модули v2; без переменной старый
  путь не меняется. v2 требует волну в 64 lane, а `spirv-check` сканирует шейдерные архивы игры
  без GPU; в Windows-кросс-сборке без SPIRV-Tools модули отмечаются как непроверенные.
- **Метки конца конвейера по умолчанию пишет процессор**: A/B 2026-11-02 не нашёл выигрыша от
  GPU-меток (ПК в пределах 1 % шума между прогонами, Deck медиана +0,9 % в шуме), а также они —
  предполагаемая причина порчи кучи в #32; теперь метку после GPU пишет процессор.
  `BB_GPU_LABELS=1` возвращает путь GPU (`BB_GPU_LABELS_PORTABLE=1` — переносимые обновления).
- **Защита buffer cache** (из `SrShadowy/bloodborne_pc@d390bb2`, автор SrShadowy): привязка
  нулевого размера больше не заворачивает `device_addr + size - 1` и не читает за таблицей
  страниц арены; привязка больше чем на две страницы по 4 ГиБ или за таблицей пишет в лог
  (с ограничением частоты) и уходит в запасной путь через stream-буфер вместо assert.
  `EnsureResident` также принимает null-арену.
- **Гейт движения для генерации кадров** (из `SrShadowy/bloodborne_pc@a5bdf0c`, автор
  SrShadowy): при включённой генерации кадров векторы движения выбираются пространственным
  апскейлером, а draw, у которого палитра костей не меняется, но объект движется
  (`Anchor::Moved`), считается движущимся. Правка `vk_object_motion.cpp`, убиравшая проверку
  `object_motion`/`UpscalerOff`, не взята.
- **Вторичные контексты теней** (из `bloodborne-mac/bloodborne-runtime@e8e14a3`, Pablo Souza):
  контекст рендера с владельцем по +0x1b90 держит динамические тени выключенными; их повторное
  включение оставляло его GX-воркер без контекста теней.
- **Отклонённые драйвером графические конвейеры** (из `bloodborne-mac/bloodborne-runtime@332a775`,
  Pablo Souza): неудачный `vkCreateGraphicsPipelines` пишет в лог (с ограничением частоты), а его
  draw пропускаются вместо assert; отклонённый ключ не попадает в хранилище конвейеров, поэтому
  следующий запуск его не переиспользует. Отклонённые драйвером записи кэша по-прежнему
  пересобирают кэш.
- **Нулевые таблицы SRT walker** (из `ayozetr/bloodborne_linux@4a001fa5`, ayozetr и
  nick24051998): нулевой указатель таблицы обнуляет её поддерево в плоском буфере вместо падения
  на каждом draw (2068 загрузок в 37 шейдерах у Эбриетас в прогоне автора).
- **Compute clear только при совпадающем формате** (из `godlyfast/bloodborne_pc@006fa719`, Tim):
  `IsComputeImageClear` больше не подменяет clear-шейдер игры, когда кэшированное изображение
  сделано в другом формате (маска SSR после загрузки: R8G8B8A8Unorm, записанный как биты
  R32Sfloat, размазывал мир). Нераспознанные форматы тоже идут через шейдер; бит эксперимента
  262144 возвращает старый путь (бит 512 — ShadowGpuWrites в том же числе).
- **Clear-шейдер без кэшированного изображения** (#426): проверка формата выше решает только
  тогда, когда в кэше текстур есть изображение по адресу цели. Если его нет (`NO-IMAGE` в
  `BB_DISPATCH_LOG`, очистка 15 МБ после создания персонажа на Windows/NVIDIA), подменять нечего,
  и clear-шейдер игры по-прежнему пишет эту память на месте: это явное ограничение, а не
  исправление стоимости dispatch. `BB_IMAGE_CLEAR_LOG=1` теперь называет такую цель; отказ по
  формату по-прежнему имеет номер 7.
- **Импорт памяти хоста на интегрированных GPU** (#406, двухпроходный fallback из комментария
  Wooloomooloo2): импорт указателя хоста сначала берёт типы, работавшие раньше (HOST_VISIBLE без
  DEVICE_LOCAL), и только если ни один не разрешён — DEVICE_LOCAL|HOST_VISIBLE интегрированного
  GPU (ANV на Iris Xe и Arc делает DEVICE_LOCAL все типы). На дискретных GPU выбор прежний;
  выбранный запасной тип пишется в лог один раз.
- **Две страницы гостевой арены при старте** (из `GoncaloLobo0/bloodborne_pc_win@568c68b8`,
  Lobastico000): 8 ГиБ арены над первыми двумя страницами по 4 ГиБ гостевой базы создаются в
  конструкторе (модель памяти арены), поэтому обычная первая привязка через границу не
  переносит одностраничные арены посреди игры.
- **Байты render-target в VRAM** (перенос из `CharlExMachina/pera-bloodborne@d005b1e4`, Carlos
  Eduardo Pérez Villanueva): байты, целиком лежащие в записанных GPU изображениях, считаются
  известными, и буфер кадрового размера поверх хвоста render-target больше не уходит в system
  memory навсегда. Смешанный записанный диапазон один раз демотируется перед dynamic.
  `BB_LAYER_IMAGE_BYTES=1` и `BB_LAYER_MIXED_SECOND_CHANCE=1` (по умолчанию выключены до A/B).
- **Mip bias сцены для FSR** (из `CharlExMachina/pera-bloodborne@e40711cd`, Carlos Eduardo
  Pérez Villanueva): `log2(render /
  output) - 1` для FSR 3.1, FSR 4 и FSR 4.1.1, включая Native AA, по гайдам AMD; DLSS
  сохраняет простое отношение, TAA, FSR 1 и без апскейлера — 0.
  `BB_SCENE_MIP_BIAS_OFFSET=<offset>` заменяет -1 (0 возвращает прежний bias).
- **Сброс истории апскейлера на склейке камеры** (из `CharlExMachina/pera-bloodborne@b5d7ae51`,
  Carlos Eduardo Pérez Villanueva):
  сдвиг камеры больше 2 единиц вида или поворот больше 45 градусов за кадр считается склейкой;
  следующий кадр начинается без истории, а не смешивается с прошлым планом.
  `BB_CAMERA_CUT=<distance>,<degrees>`, `=0` выключает.
- **Нажатие, закрывающее оверлей, не уходит в игру** (из
  `bloodborne-mac/bloodborne-runtime@a4a82dc`, Pablo Souza): кнопки, удерживаемые в момент
  возврата ввода, маскируются до отпускания — Cross/Enter больше не открывает заново ввод имени.
- **Круглая мёртвая зона стика** (идея из `ayozetr/bloodborne_linux@a0f120f5`, ayozetr и Awaken;
  репозиторий GPL-3.0, код не копировался, реализация своя): мёртвая зона берётся по длине
  стика, а не по каждой оси, с сохранением направления. `BB_PAD_DEADZONE_RADIAL=0` возвращает
  покомпонентную зону.
- **CLI `bb-probe` и диагностика shader recipes** (из `SrShadowy/bloodborne_pc@49250fe`,
  SrShadowy):
  `--help`, проверка числа аргументов каждой команды вместо проваливания в запуск игры; битый
  `profile.bin` и несовпадение версий сообщаются, а не молчаливый 0; шейдерные архивы ищутся в
  `dvdroot_ps4/shader`, `shader/` или самой папке, `eboot.bin` — до двух уровней выше; `run.sh`
  ищет `shader_recipes.bin` и в `dist/`.

## По-русски

- **Ткань, растения и эффекты на высоком FPS** (из форка ayozetr: `850c7869` и `a9f292a7`,
  авторы ayozetr, ethan, nick24051998; файлы GPL-2.0-or-later, переписано на хуки): шаг ткани и
  растений — устойчивое время (следует за кадром не более чем на 5 % за кадр и не больше 1/30 с),
  демпфирование ткани — в секунду, как при 60 FPS, а первый шаг Verlet за кадр скорректирован по
  времени; плащи и юбки больше не развеваются и не дёргаются от рывка кадра. Эффекты получают
  целые шаги 1/60 с из накопителя, а не измеренное время кадра, и кадр без целого шага пропускает
  обновление, поэтому их частицы не копятся выше 60 FPS («гул земли» у Эбриетас). Наш фикс
  жёсткости по числу решений остаётся; правка жёсткости изгиба из форка не взята: обе уменьшают
  ту же эффективную жёсткость ткани примерно в 30/fps раз (обратно отношению частоты кадров к
  30 FPS), и вместе они уменьшили бы её дважды. `BB_CLOTH_TIME=0`, `BB_CLOTH_DAMPING=0` и
  `BB_EFFECT_TIME=0` возвращают время кадра.
- **Онлайн-событие без данных**: ветка 0 читала строку из данных события без проверки и падала в
  Сне охотника после таймаута `ss.info` (гостевой адрес 0x1eb56b7); событие без данных теперь
  идёт путём неизвестного события («не удалось»). Из форка ayozetr `eec77ba2`, авторы ayozetr и
  ethan (GPL-2.0-or-later); `BB_FIX_ONLINE_EVENT=0` выключает.

Co-authors for the next release commit:

```
Co-authored-by: AyrtonSanabio <142481010+AyrtonSanabio@users.noreply.github.com>
Co-authored-by: AndiMajore <18685571+AndiMajore@users.noreply.github.com>
Co-authored-by: Tobias Winkler <tee.winkler@live.de>
Co-authored-by: Qiming-Liu <68600416+Qiming-Liu@users.noreply.github.com>
Co-authored-by: Alexander Dzhoganov <alexander.dzhoganov@gmail.com>
```
