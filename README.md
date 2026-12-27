# LearnVulkan2

LearnVulkan2 (LVK2) is a C++20 project for studying and testing a Vulkan rendering hardware interface (RHI). The `rhi_host` library handles shader reflection and pipeline descriptions. The `LVK2::lvk2` target adds device resources, command recording and submission.

## Build and test

On Windows x64, follow the [setup instructions](docs/building.md) for Visual Studio 2022, vcpkg and the Vulkan SDK. From the repository root, run these commands in PowerShell.

```powershell
git submodule update --init
cmake --preset vcpkg -A x64
cmake --build out/build/vcpkg --config Debug
ctest --test-dir out/build/vcpkg -C Debug --output-on-failure --no-tests=error
```

For a smaller build, run just the [Host tests](docs/building.md#host-only-build).

## Repository map

| Path | Contents |
| --- | --- |
| [src/my_vulkan/](src/my_vulkan/) | Vulkan RHI and Host code |
| [src/utility/](src/utility/) | Shader compiler, task scheduler, GUI and optional RenderGraph |
| [src/test/](src/test/) | Regression tests and a [CMake consumer example](src/test/consumer/) |
| [external/](external/) | Third-party submodules and their CMake targets |
| [res/](res/) | Runtime image and shader build rules |
| [cmake/](cmake/) | CMake helpers for the root [build](CMakeLists.txt) and [preset](CMakePresets.json) |
| [docs/](docs/) | RHI documentation, including [resource lifetimes](docs/resource_lifetimes.md) |
| [learning/](learning/README.md) | Lessons, reference sheets and study plans |
| [learning-records/](learning-records/) | Study notes and progress |
