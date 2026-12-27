# LVK2 phase 0 · Debug baseline and handoff

Verified on 2026-12-27 at `9148d0b3f739f2eb105d00182e5a2733ab9f71a7`. Phase 0 changes documentation only. The existing edit to `learning-records/0006-ue-rendering-phase2.md` stays local and unstaged.

## Reproduce the full build

Use PowerShell in a fresh checkout of that commit. Run `git submodule update --init` and check all eight revisions with `git submodule status`. This run used a local clone in `out/phase0` with submodules cloned locally. Avoid a `build*` parent directory because the root source filter excludes those paths.

The machine ran Windows 10 x64, CMake/CTest 3.24.2, Visual Studio 2022 with MSVC 19.44.35229, Windows SDK 10.0.26100.0 and Vulkan SDK 1.4.350.0. `VCPKG_ROOT` pointed to `E:\GitStorage\vcpkg` (`faf665cf8a`, `x64-windows`). Both `VK_SDK_PATH` and `VULKAN_SDK` pointed to `C:\VulkanSDK\1.4.350.0` for shaderc and glslangValidator.

```powershell
cmake --preset vcpkg -A x64
cmake --build build --config Debug --parallel 8 | Tee-Object -FilePath build/phase0-build.log
ctest --test-dir build -C Debug --output-on-failure --no-tests=error
```

Configure, build and CTest exited 0. **2/2 passed** in 3.84 s total (`rhi_host_tests` 0.79 s, `learn_vulkan_tests` 2.97 s). CMake reported unused OpenVDB/NanoVDB preset variables. MSVC reported C4819 in vk-bootstrap and C4297 for possible throws in the `DeviceContext` and `QueueDependency` destructors.

The root `CMakeLists.txt` includes `cmake/rhi_host.cmake`. `run_cmake.bat` initializes submodules and configures with the sole preset, `vcpkg`. Run CTest immediately after building because configurations share `bin/`. Device configuration rewrote tracked `src/config.h` with absolute paths inside the disposable clone.

## Host-only check in the original workspace

```powershell
cmake --preset vcpkg -B build_phase0_host -A x64 -DLEARN_VULKAN_BUILD_DEVICE=OFF
cmake --build build_phase0_host --config Debug --parallel 8
ctest --test-dir build_phase0_host -C Debug --output-on-failure --no-tests=error
```

All three commands exited 0. CTest passed `rhi_host_tests` (1/1, 0.66 s total). This configuration stops before the device target and exercises shader, program, pipeline layout and render pass finalization.

## Coverage limits

- `LEARN_VULKAN_BUILD_DEVICE=ON` adds `learn_vulkan_tests`, which repeats the Host checks and covers commands, submissions, lifetimes, allocations and acceleration structures. RenderGraph and `LEARN_VULKAN_GPU_TESTS` default off. The CLAS and PTLAS hardware checks returned early because `LEARN_VULKAN_CLAS_GPU_TESTS` and `LEARN_VULKAN_PTLAS_GPU_TESTS` were unset.
- A configure-only probe in the original workspace (`cmake --preset vcpkg -B build_phase0 -A x64`, exit 0) included ignored `src/shader_binding_tests.cpp` via the recursive glob. It includes the missing `my_vulkan/pipeline/render_pass.h`. The existing `build/` cache masks this with a local `tracked_sources.cmake` filter. CMake checks for `src/test/shader_binding_tests.cpp`, absent in both trees, so the shader-binding call and separate GPU test registration are disabled.

## Phase 1 handoff

Start a new conversation from the phase 0 documentation commit. The generated `learn_vulkan` project compiles all 17 tracked test translation units alongside runtime sources. Separate test executables from a reusable runtime library. Migrate the original workspace's ignored shader-binding tests to current APIs under `src/test` and track them. Verify a fresh clone contains all tests, the runtime compiles no test entry point, and CTest runs the Host suite with GPU prerequisites explicit.
