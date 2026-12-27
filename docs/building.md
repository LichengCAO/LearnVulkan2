# Building and testing LVK2

## Windows x64 setup

Install Git, CMake 3.22 or newer and Visual Studio 2022 with the Desktop development with C++ workload and a Windows SDK. The [vcpkg preset](../CMakePresets.json) uses the Visual Studio 2022 generator and the `x64-windows` triplet.

1. [Set up vcpkg](https://learn.microsoft.com/en-us/vcpkg/get_started/get-started) and set `VCPKG_ROOT` to the directory containing `scripts/buildsystems/vcpkg.cmake`.
2. Install a recent [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows) with Vulkan headers, shaderc and glslangValidator. Set `VULKAN_SDK` to the SDK root. The [shader build rules](../res/CMakeLists.txt) look for glslangValidator under `VK_SDK_PATH` or `VULKAN_SDK`.
3. Open PowerShell in the repository root. Set the second SDK variable and fetch the pinned dependencies.

```powershell
$env:VK_SDK_PATH = $env:VULKAN_SDK
git submodule update --init
```

## Runtime and tests

```powershell
cmake --preset vcpkg -A x64
cmake --build out/build/vcpkg --config Debug
ctest --test-dir out/build/vcpkg -C Debug --output-on-failure --no-tests=error
```

[run_cmake.bat](../run_cmake.bat) combines submodule initialization and preset configuration. Run the build and CTest commands separately.

Local build trees are kept under `out/build/`. Older build trees are preserved in `out/build/archive/` as reference artifacts. Their CMake caches contain the original absolute paths, so configure a fresh build in one of the documented directories instead of building an archived tree.

Visual Studio places Debug executables in `out/build/vcpkg/bin/Debug/`. For a different C++20 toolchain, configure a fresh tree with `cmake -S . -B out/build/custom`. For single-config generators, add `-DCMAKE_BUILD_TYPE=Debug` at configure time. Use that same tree for build and CTest.

The default build creates `learn_vulkan_runtime` (linked as `LVK2::lvk2`) and registers `rhi_host_tests` and `learn_vulkan_tests`. Static GLFW builds also register `window_owner_tests`.

## Host-only build

Use a separate build directory to check reflection and pipeline descriptions without building the Vulkan runtime.

```powershell
cmake --preset vcpkg -A x64 -B out/build/host-only -DLEARN_VULKAN_BUILD_DEVICE=OFF
cmake --build out/build/host-only --config Debug
ctest --test-dir out/build/host-only -C Debug --output-on-failure --no-tests=error
```

This runs `rhi_host_tests`. Both test configurations require shaderc. If CMake cannot find it, set `SHADERC_INCLUDE_DIR` to the directory containing `shaderc/shaderc.hpp` and `SHADERC_LIBRARY` to the full library path. For shared shaderc on Windows, make `shaderc_shared.dll` available on `PATH` or set `SHADERC_RUNTIME_LIBRARY` to its full path.

## Optional configuration

Append these flags to the configure command, then rebuild before running CTest.

| Flag | Effect |
| --- | --- |
| `-DBUILD_TESTING=OFF` | Build libraries only. With the optional shader compiler off, this also removes the shaderc requirement. |
| `-DLVK2_ENABLE_SHADER_COMPILER=ON` | Build `LVK2::shader_compiler` for GLSL compilation even when tests are disabled. |
| `-DLVK2_ENABLE_RENDER_GRAPH=ON` | Enable RenderGraph in the runtime and add `render_graph_no_extensions` when testing. |
| `-DLEARN_VULKAN_GPU_TESTS=ON` | Register `learn_vulkan_gpu_tests` in the runtime test build for headless Vulkan 1.3 shader binding checks. |

CLAS and PTLAS hardware checks have separate opt-ins. On supported devices, set `LEARN_VULKAN_CLAS_GPU_TESTS=1` or `LEARN_VULKAN_PTLAS_GPU_TESTS=1` in the environment before running the runtime tests.
