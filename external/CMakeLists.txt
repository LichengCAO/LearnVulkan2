# Keep dependency options local to the LVK2 subtree.
set(SPIRV_REFLECT_STATIC_LIB ON)
set(SPIRV_REFLECT_EXECUTABLE OFF)
set(ENKITS_BUILD_EXAMPLES OFF)
set(GLFW_BUILD_DOCS OFF)
set(GLFW_INSTALL OFF)
set(VOLK_PULL_IN_VULKAN OFF)

add_subdirectory(glfw)
add_subdirectory(glm)
add_subdirectory(vk-bootstrap)
if(MSVC)
    target_compile_options(vk-bootstrap PRIVATE /utf-8)
endif()
add_subdirectory(volk)
add_subdirectory(vma)
add_subdirectory(spirv_reflect)
add_subdirectory(enkiTS)
target_link_libraries(volk PUBLIC Vulkan::Headers)

add_library(lvk2_imgui STATIC
    imgui/imgui.cpp
    imgui/imgui_demo.cpp
    imgui/imgui_draw.cpp
    imgui/imgui_tables.cpp
    imgui/imgui_widgets.cpp
    imgui/backends/imgui_impl_glfw.cpp
    imgui/backends/imgui_impl_vulkan.cpp
    imgui/misc/cpp/imgui_stdlib.cpp)
target_include_directories(lvk2_imgui PUBLIC imgui imgui/backends)
target_compile_definitions(lvk2_imgui PRIVATE IMGUI_IMPL_VULKAN_USE_VOLK)
target_link_libraries(lvk2_imgui PRIVATE glfw volk)

set_target_properties(glfw glm vk-bootstrap volk VulkanMemoryAllocator
    spirv-reflect-static lvk2_imgui enkiTS PROPERTIES FOLDER "ThirdParty")
