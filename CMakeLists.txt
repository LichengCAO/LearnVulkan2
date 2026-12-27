cmake_minimum_required(VERSION 3.10)
set(CMAKE_MOUDULE_PATH ${CMAKE_MOUDULE_PATH} "${CMAKE_SOURCE_DIR}/cmake")

project(learn_vulkan)

#find_package(Vulkan REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/bin")

##set output directory for realse and debug for visual studio
foreach(OUTPUTCONFIG ${CMAKE_CONFIGURATION_TYPES})
    string( TOUPPER ${OUTPUTCONFIG} OUTPUTCONFIG )
    set( CMAKE_RUNTIME_OUTPUT_DIRECTORY_${OUTPUTCONFIG} ${CMAKE_RUNTIME_OUTPUT_DIRECTORY} )
    set( CMAKE_LIBRARY_OUTPUT_DIRECTORY_${OUTPUTCONFIG} ${CMAKE_LIBRARY_OUTPUT_DIRECTORY} )
    set( CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${OUTPUTCONFIG} ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY} )
endforeach()

# Source - https://stackoverflow.com/q
# Posted by Jepessen
# Retrieved 2025-12-19, License - CC BY-SA 4.0
# set up visual studio
if(MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /Zc:__cplusplus /Zc:preprocessor")
endif()

#show folder in IDE
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

option(BUILD_TESTING "Build and register the LVK2 tests" ON)
if(BUILD_TESTING)
    enable_testing()
endif()
include(cmake/rhi_host.cmake)
if(NOT LEARN_VULKAN_BUILD_DEVICE)
    return()
endif()

#add_subdirectory(src)
configure_file (
    "${PROJECT_SOURCE_DIR}/src/config.h.in"
    "${PROJECT_SOURCE_DIR}/src/config.h"
)

add_subdirectory(external)
add_subdirectory(res)
set_target_properties(ExternalLibs PROPERTIES FOLDER "ThirdParty")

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
    src/utility/hash_util.cpp
    src/utility/my_gui.cpp
    src/utility/render_graph/render_graph.cpp
    src/utility/render_graph/render_graph_instance.cpp
    src/utility/task_scheduler.cpp
    src/utility/utils.cpp)
file(GLOB_RECURSE RUNTIME_HEADERS "src/my_vulkan/*.h" "src/utility/*.h")
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES ${RUNTIME_SOURCES} ${RUNTIME_HEADERS})
add_library(learn_vulkan_runtime STATIC
    ${RUNTIME_SOURCES} ${RUNTIME_HEADERS} src/common.h src/config.h)
target_include_directories(learn_vulkan_runtime PUBLIC
    src/my_vulkan
    src/my_vulkan/command
    src/my_vulkan/pipeline
    src/my_vulkan/render_context
    src/my_vulkan/resource
    src/utility
    src/utility/render_graph)
target_link_libraries(learn_vulkan_runtime PUBLIC ExternalLibs rhi_host)
if(MSVC)
    target_compile_options(learn_vulkan_runtime PRIVATE /EHsc /utf-8)
endif()

if(BUILD_TESTING)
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
        src/test/create_info_finalize_tests.cpp
        src/test/descriptor_pool_tests.cpp
        src/test/inline_execution_tests.cpp
        src/test/main.cpp
        src/test/partitioned_acceleration_structure_tests.cpp
        src/test/resource_lifetime_tests.cpp
        src/test/resource_submission_tests.cpp
        src/test/sampler_creation_tests.cpp
        src/test/shader_binding_tests.cpp)
    target_link_libraries(learn_vulkan_tests PRIVATE learn_vulkan_runtime "${SHADERC_LIBRARY}")
    target_include_directories(learn_vulkan_tests PRIVATE "${SHADERC_INCLUDE_DIR}")
    if(MSVC)
        target_compile_options(learn_vulkan_tests PRIVATE /EHsc /utf-8)
    endif()
    if(SHADERC_RUNTIME_LIBRARY)
        add_custom_command(TARGET learn_vulkan_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${SHADERC_RUNTIME_LIBRARY}" "$<TARGET_FILE_DIR:learn_vulkan_tests>")
    endif()
    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT learn_vulkan_tests)
    add_test(NAME learn_vulkan_tests COMMAND learn_vulkan_tests)
    option(LEARN_VULKAN_GPU_TESTS "Enable headless Vulkan 1.3 shader binding smoke tests" OFF)
    if(LEARN_VULKAN_GPU_TESTS)
        add_test(NAME learn_vulkan_gpu_tests COMMAND learn_vulkan_tests)
        set_tests_properties(learn_vulkan_gpu_tests PROPERTIES
            ENVIRONMENT "LEARN_VULKAN_GPU_TESTS=1" RUN_SERIAL TRUE)
    endif()
endif()

