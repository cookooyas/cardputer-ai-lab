cmake_minimum_required(VERSION 3.20)

project(CardputerAILab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(tinyai STATIC
    inference_core/operators.cpp
    inference_core/type_sizes.cpp
    inference_core/pointer_lab.cpp
    inference_core/memory_lab.cpp
    inference_core/memory/memory_arena.cpp
)

target_include_directories(tinyai PUBLIC
    inference_core
)

add_executable(host_runtime
    host_runtime/main.cpp
)

target_link_libraries(host_runtime PRIVATE tinyai)