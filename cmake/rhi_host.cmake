option(LEARN_VULKAN_BUILD_DEVICE "Build the Vulkan runtime and device regression tests" ON)

if(NOT TARGET Vulkan::Headers)
    find_path(LEARN_VULKAN_INCLUDE_DIR NAMES vulkan/vk_platform.h
        HINTS "${SHADERC_INCLUDE_DIR}" ENV VULKAN_SDK ENV VK_SDK_PATH PATH_SUFFIXES include)
    if(LEARN_VULKAN_INCLUDE_DIR)
        add_library(Vulkan::Headers INTERFACE IMPORTED)
        set_target_properties(Vulkan::Headers PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${LEARN_VULKAN_INCLUDE_DIR}")
    else()
        include(FetchContent)
        FetchContent_Declare(Vulkan-Headers GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers GIT_TAG v1.4.335)
        FetchContent_MakeAvailable(Vulkan-Headers)
    endif()
endif()

if(NOT LEARN_VULKAN_BUILD_DEVICE)
    set(SPIRV_REFLECT_EXECUTABLE OFF)
    set(SPIRV_REFLECT_STATIC_LIB ON)
    add_subdirectory(external/spirv_reflect)
endif()

add_library(rhi_host STATIC
    src/my_vulkan/pipeline/private/render_pass_desc.cpp
    src/my_vulkan/pipeline/private/pipeline_layout_create_info.cpp
    src/my_vulkan/pipeline/private/shader_module_create_info.cpp
    src/my_vulkan/pipeline/private/shader_program_create_info.cpp
    src/my_vulkan/pipeline/private/shader_reflect.cpp
    src/my_vulkan/pipeline/private/shader_program_reflection.cpp)
target_compile_features(rhi_host PUBLIC cxx_std_20)
target_include_directories(rhi_host PUBLIC src external/glm)
target_link_libraries(rhi_host PUBLIC Vulkan::Headers PRIVATE spirv-reflect-static)
if(MSVC)
    target_compile_options(rhi_host PUBLIC /Zc:__cplusplus /Zc:preprocessor /utf-8 PRIVATE /EHsc)
endif()

# Reflection and loading precompiled SPIR-V do not require the GLSL compiler.
if(LVK2_ENABLE_SHADER_COMPILER OR LVK2_BUILD_TESTS)
    find_path(SHADERC_INCLUDE_DIR NAMES shaderc/shaderc.hpp
        HINTS ENV VK_SDK_PATH ENV VULKAN_SDK PATH_SUFFIXES include)
    find_library(SHADERC_LIBRARY NAMES shaderc_shared shaderc_combined
        HINTS ENV VK_SDK_PATH ENV VULKAN_SDK PATH_SUFFIXES lib)
    if(NOT SHADERC_INCLUDE_DIR OR NOT SHADERC_LIBRARY)
        message(FATAL_ERROR "LVK2 tests and runtime shader compilation require shaderc. Set SHADERC_INCLUDE_DIR and SHADERC_LIBRARY.")
    endif()
    if(WIN32 AND SHADERC_LIBRARY MATCHES "shaderc_shared(d)?[.]lib$")
        find_file(SHADERC_RUNTIME_LIBRARY NAMES shaderc_shared.dll shaderc_sharedd.dll
            HINTS ENV VK_SDK_PATH ENV VULKAN_SDK PATH_SUFFIXES bin)
    endif()

    add_library(LVK2::shaderc UNKNOWN IMPORTED)
    set_target_properties(LVK2::shaderc PROPERTIES
        IMPORTED_LOCATION "${SHADERC_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${SHADERC_INCLUDE_DIR}")
    add_library(lvk2_shader_compiler STATIC src/utility/shader_compiler.cpp)
    add_library(LVK2::shader_compiler ALIAS lvk2_shader_compiler)
    target_compile_features(lvk2_shader_compiler PUBLIC cxx_std_20)
    target_include_directories(lvk2_shader_compiler PUBLIC src)
    target_link_libraries(lvk2_shader_compiler PRIVATE LVK2::shaderc)
    if(MSVC)
        target_compile_options(lvk2_shader_compiler PRIVATE /EHsc /utf-8)
    endif()
endif()

if(LVK2_BUILD_TESTS)
    set(RHI_HOST_TEST_SOURCES
        src/test/create_info_finalize_host_tests.cpp
        src/test/render_pass_finalize_tests.cpp)
    add_executable(rhi_host_tests ${RHI_HOST_TEST_SOURCES})
    target_compile_definitions(rhi_host_tests PRIVATE RHI_HOST_TEST_MAIN)
    target_link_libraries(rhi_host_tests PRIVATE rhi_host LVK2::shader_compiler)
    if(MSVC)
        target_compile_options(rhi_host_tests PRIVATE /EHsc)
    endif()
    if(SHADERC_RUNTIME_LIBRARY)
        add_custom_command(TARGET rhi_host_tests POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${SHADERC_RUNTIME_LIBRARY}" "$<TARGET_FILE_DIR:rhi_host_tests>")
    endif()
    add_test(NAME rhi_host_tests COMMAND rhi_host_tests)
endif()
