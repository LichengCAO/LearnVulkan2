cmake_minimum_required(VERSION 3.22)
project(learn_vulkan LANGUAGES C CXX)

if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
endif()
if(NOT DEFINED CMAKE_LIBRARY_OUTPUT_DIRECTORY)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
endif()

# A parent's BUILD_TESTING controls its own tests, not the LVK2 suite.
set(LVK2_BUILD_TESTS OFF)
if(PROJECT_IS_TOP_LEVEL)
    option(BUILD_TESTING "Build and register the LVK2 tests" ON)
    if(BUILD_TESTING)
        set(LVK2_BUILD_TESTS ON)
        enable_testing()
    endif()
endif()
option(LVK2_ENABLE_SHADER_COMPILER "Build the optional shaderc-based GLSL compiler" OFF)

include(cmake/rhi_host.cmake)
if(NOT LEARN_VULKAN_BUILD_DEVICE)
    return()
endif()
option(LVK2_ENABLE_RENDER_GRAPH "Build RenderGraph support in LVK2::lvk2" OFF)

add_subdirectory(external EXCLUDE_FROM_ALL)
configure_file(src/config.h.in generated/config.h)

# The Host translation units are owned by rhi_host in both configurations.
set(RUNTIME_SOURCES
    src/my_vulkan/allocator/private/descriptor_pool_pages.cpp
    src/my_vulkan/allocator/private/descriptor_set_layout_allocator.cpp
    src/my_vulkan/allocator/private/fence_allocator.cpp
    src/my_vulkan/allocator/private/memory_allocator.cpp
    src/my_vulkan/allocator/private/pipeline_allocator.cpp
    src/my_vulkan/allocator/private/pipeline_layout_allocator.cpp
    src/my_vulkan/allocator/private/render_target_cache.cpp
    src/my_vulkan/allocator/private/sampler_allocator.cpp
    src/my_vulkan/allocator/private/semaphore_allocator.cpp
    src/my_vulkan/allocator/private/shader_module_allocator.cpp
    src/my_vulkan/command/command_buffer.cpp
    src/my_vulkan/command/command_buffer_commands.cpp
    src/my_vulkan/command/command_pool.cpp
    src/my_vulkan/command/private/command.cpp
    src/my_vulkan/command/private/stored_commands.cpp
    src/my_vulkan/core_owner.cpp
    src/my_vulkan/device.cpp
    src/my_vulkan/pipeline/private/compute_shader_program.cpp
    src/my_vulkan/pipeline/private/framebuffer_desc.cpp
    src/my_vulkan/pipeline/private/graphics_shader_program.cpp
    src/my_vulkan/pipeline/private/pipeline_layout.cpp
    src/my_vulkan/pipeline/private/ray_tracing_shader_program.cpp
    src/my_vulkan/pipeline/private/shader.cpp
    src/my_vulkan/render_context/device_context.cpp
    src/my_vulkan/render_context/private/frame_slot.cpp
    src/my_vulkan/render_context/private/submission_manager.cpp
    src/my_vulkan/resource/buffer.cpp
    src/my_vulkan/resource/descriptor.cpp
    src/my_vulkan/resource/image.cpp
    src/my_vulkan/resource/private/acceleration_structure.cpp
    src/my_vulkan/resource/private/cluster_acceleration_structure.cpp
    src/my_vulkan/resource/private/image_storage.cpp
    src/my_vulkan/resource/private/partitioned_acceleration_structure.cpp
    src/my_vulkan/resource/sampler.cpp
    src/my_vulkan/swapchain_owner.cpp
    src/my_vulkan/window_owner.cpp
    src/utility/my_gui.cpp
    src/utility/task_scheduler.cpp
    src/utility/utils.cpp)
if(LVK2_ENABLE_RENDER_GRAPH)
    list(APPEND RUNTIME_SOURCES
        src/utility/render_graph/render_graph.cpp
        src/utility/render_graph/render_graph_instance.cpp)
endif()
file(GLOB_RECURSE RUNTIME_HEADERS "src/my_vulkan/*.h" "src/utility/*.h")
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES ${RUNTIME_SOURCES} ${RUNTIME_HEADERS})
add_library(learn_vulkan_runtime STATIC
    ${RUNTIME_SOURCES} ${RUNTIME_HEADERS} src/common.h)
add_library(LVK2::lvk2 ALIAS learn_vulkan_runtime)
target_compile_definitions(learn_vulkan_runtime PUBLIC
    MY_VULKAN_ENABLE_RENDER_GRAPH=$<BOOL:${LVK2_ENABLE_RENDER_GRAPH}>)
target_include_directories(learn_vulkan_runtime
    PUBLIC src/my_vulkan src/my_vulkan/command src/my_vulkan/resource
    PRIVATE src/my_vulkan/pipeline src/my_vulkan/render_context src/utility src/utility/render_graph
            "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(learn_vulkan_runtime
    PUBLIC rhi_host glfw glm vk-bootstrap volk VulkanMemoryAllocator
    PRIVATE lvk2_imgui enkiTS)
if(MSVC)
    target_compile_options(learn_vulkan_runtime PRIVATE /EHsc)
endif()

if(PROJECT_IS_TOP_LEVEL)
    add_subdirectory(res)
endif()

if(LVK2_BUILD_TESTS)
    add_executable(learn_vulkan_tests
        ${RHI_HOST_TEST_SOURCES}
        src/test/acceleration_structure_gpu_layout_tests.cpp
        src/test/buffer_allocation_tests.cpp
        src/test/clas_buffer_test_fixture.h
        src/test/clas_gpu_tests.cpp
        src/test/clas_pipeline_tests.cpp
        src/test/clas_resource_tests.cpp
        src/test/command_buffer_tests.cpp
        src/test/command_pool_tests.cpp
        src/test/compute_ray_tracing_pipeline_allocator_tests.cpp
        src/test/create_info_finalize_tests.cpp
        src/test/descriptor_pool_tests.cpp
        src/test/device_core_test_probe.h
        src/test/graphics_pipeline_allocator_tests.cpp
        src/test/inline_execution_tests.cpp
        src/test/main.cpp
        src/test/partitioned_acceleration_structure_tests.cpp
        src/test/resource_lifetime_tests.cpp
        src/test/resource_submission_tests.cpp
        src/test/sampler_creation_tests.cpp
        src/test/shader_binding_tests.cpp
        src/test/swapchain_tests.cpp)
    target_link_libraries(learn_vulkan_tests PRIVATE LVK2::lvk2 LVK2::shader_compiler LVK2::shaderc)
    if(MSVC)
        target_compile_options(learn_vulkan_tests PRIVATE /EHsc)
    endif()
    if(SHADERC_RUNTIME_LIBRARY)
        add_custom_command(TARGET learn_vulkan_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${SHADERC_RUNTIME_LIBRARY}" "$<TARGET_FILE_DIR:learn_vulkan_tests>")
    endif()
    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT learn_vulkan_tests)
    add_test(NAME learn_vulkan_tests COMMAND learn_vulkan_tests)

    # Use a static archive for GLFW stubs to avoid DLL imports or duplicate
    # object definitions. The swapchain suite always uses the null platform.
    get_target_property(glfw_type glfw TYPE)
    if(glfw_type STREQUAL "STATIC_LIBRARY")
        # Supply the loader only in this executable. The production core and
        # vk-bootstrap then initialize through the stub Vulkan entry points.
        add_executable(window_owner_tests
            src/test/window_owner_tests.cpp
            src/test/core_owner_tests.cpp
            src/my_vulkan/core_owner.cpp)
        target_compile_definitions(window_owner_tests PRIVATE volkInitialize=InitializeTestVolk)
        target_link_libraries(window_owner_tests PRIVATE LVK2::lvk2)
        if(MSVC)
            target_compile_options(window_owner_tests PRIVATE /EHsc)
        endif()
        add_test(NAME window_owner_tests COMMAND window_owner_tests)
    else()
        message(STATUS "Skipping window_owner_tests because GLFW stubs require static GLFW")
    endif()

    if(LVK2_ENABLE_RENDER_GRAPH)
        add_test(NAME render_graph_first_submit_failure
            COMMAND learn_vulkan_tests --render-graph-first-submit-failure)
        add_test(NAME render_graph_partial_submit_failure
            COMMAND learn_vulkan_tests --render-graph-partial-submit-failure)

        # Recompile only the Host planner with the extension guards unavailable.
        add_executable(render_graph_no_extensions
            src/test/render_graph_no_extensions.cpp
            src/utility/render_graph/render_graph.cpp)
        target_link_libraries(render_graph_no_extensions PRIVATE LVK2::lvk2)
        if(MSVC)
            target_compile_options(render_graph_no_extensions PRIVATE /EHsc /FItest/render_graph_no_extensions.h)
        else()
            target_compile_options(render_graph_no_extensions PRIVATE -include test/render_graph_no_extensions.h)
        endif()
        add_test(NAME render_graph_no_extensions COMMAND render_graph_no_extensions)
    endif()
    option(LEARN_VULKAN_GPU_TESTS "Enable headless Vulkan 1.3 shader binding smoke tests" OFF)
    if(LEARN_VULKAN_GPU_TESTS)
        add_test(NAME learn_vulkan_gpu_tests COMMAND learn_vulkan_tests)
        set_tests_properties(learn_vulkan_gpu_tests PROPERTIES
            ENVIRONMENT "LEARN_VULKAN_GPU_TESTS=1" RUN_SERIAL TRUE)
    endif()
endif()

