cmake_minimum_required(VERSION 3.22)
project(lvk2_consumer LANGUAGES CXX)

include(CTest)
add_subdirectory("../../.." lvk2)

add_executable(lvk2_consumer main.cpp)
target_link_libraries(lvk2_consumer PRIVATE LVK2::lvk2)

if(BUILD_TESTING)
    add_test(NAME lvk2_consumer COMMAND lvk2_consumer)
endif()
