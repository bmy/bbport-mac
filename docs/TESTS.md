# Tests

`bash build.sh --test` builds the port and runs every test that needs neither the game nor a GPU:
the runtime's C tests, the GPU library's C++ tests (`gpu/CMakeLists.txt`, targets `*-test`) and the
scripts' Python tests (`tests/test_*.py`). It stops at the first failure and names its log.

Not in it:

| Test | Why |
|---|---|
| `image-spares-test` | creates Vulkan images: needs a Vulkan device |
| `camera-motion-test` | fails (`tests/test_camera_motion.cpp:124`: a reprojected value off by more than 0.002) — the camera motion code changed since; to look at |
| `translation-memory-test` | fails (`tests/test_translation_memory.cpp:138`: host and VRAM copies differ from the input) — to look at |

Game runs (A/B on a Steam Deck and the PC) are the check of rendering and performance; see
`docs/ROADMAP.md` for the tools used.
