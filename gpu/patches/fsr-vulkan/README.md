# Local changes to gpu/third_party/fsr-vulkan

The submodule points at upstream FireBurn/FSR-Vulkan (`c64f093`). `build.sh` applies the
patches here to its working tree when they are not applied yet:

- `0001-...`: `BB_FSR4_PROFILE` (GPU time per FSR 4 pass) and `BB_FSR4_STATS` (driver
  statistics of each pass) in the FSR 4 v07 provider.
- `0002-...`: the FFX Vulkan backend never picks a protected memory type unless it asked for one.
  On RADV PHOENIX (Ryzen Z1 Extreme: ROG Ally, Legion Go) it picked one for FSR 3.1's
  device-local resources, and the scene was white or full of colored noise (#85). Also sent to
  FireBurn/FSR-Vulkan#1.
- `0003-...`: the backend's `ffxVkShaderOverride` (the port's shader recipes replace a pass's
  SPIR-V) and `ffxVkJobMark` (BB_FG_PROFILE marks) hooks, and the frame interpolation context's
  BB_FG_PROFILE line. Incremental on top of 0001 and 0002; without it the build links with
  undefined references to both hooks (#404).

bbport (macOS) adds (applied in name order with upstream's):

- `0002-Narrow-FSR3-debug-messages-on-stderr.patch`: portable FSR 3's messages printed narrow
  (`fwprintf` made stderr wide-oriented for the whole process, and the host's own `fprintf`
  diagnostics were then dropped).
- `0004-...`: a unified-memory fallback in `findMemoryTypeIndex` (KosmicKrisp has one memory
  type, device-local and host-visible).
- `0005-...`: every FFX Vulkan backend failure says where (`ffx_vk.cpp:<line>` on stderr).
  Made on top of upstream's 0003 (was 0003 before upstream's 0003 came).
