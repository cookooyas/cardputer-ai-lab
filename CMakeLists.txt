cmake_minimum_required(VERSION 3.20)

project(CardputerAILab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(tinyai STATIC

    inference_core/operators.cpp

    inference_core/memory/memory_arena.cpp
    inference_core/memory/memory_planner.cpp

    inference_core/profiles/hardware_profile.cpp

    inference_core/math/vector_ops.cpp
    inference_core/math/matrix_ops.cpp
    inference_core/math/activation_ops.cpp

    inference_core/nn/neuron.cpp
    inference_core/nn/dense_layer.cpp
)

target_include_directories(
    tinyai PUBLIC inference_core
)

add_library(tinyai_labs STATIC

    tests/labs/basics/type_sizes.cpp
    tests/labs/basics/pointer_lab.cpp
    tests/labs/basics/memory_lab.cpp

    tests/labs/memory/arena_lab.cpp
    tests/labs/memory/tracker_lab.cpp

    tests/labs/profiles/profile_lab.cpp

    tests/labs/math/dot_product_lab.cpp
    tests/labs/math/matrix_lab.cpp

    tests/labs/nn/neuron_lab.cpp
    tests/labs/nn/network_lab.cpp

    tests/labs/memory/ping_pong_lab.cpp

    tests/labs/nn/stream_model_lab.cpp
    tests/labs/nn/tiled_model_lab.cpp

    tests/labs/nn/trained_model_lab.cpp
)

target_include_directories(
    tinyai_labs PUBLIC tests
)

target_link_libraries(
    tinyai_labs PUBLIC tinyai
)

add_executable(
    host_runtime
    host_runtime/main.cpp
)

target_link_libraries(
    host_runtime PRIVATE tinyai_labs
)

add_executable(
    weight_stream_lab
    host_runtime/weight_stream_lab.cpp
)

target_link_libraries(
    weight_stream_lab PRIVATE tinyai
)

add_executable(
    storage_stream_lab
    host_runtime/storage_stream_lab.cpp
)

target_link_libraries(
    storage_stream_lab PRIVATE tinyai_labs
)

add_executable(
    tiled_stream_lab
    host_runtime/tiled_stream_lab.cpp
)

target_link_libraries(
    tiled_stream_lab PRIVATE tinyai_labs
)

add_executable(
    trained_model_lab
    host_runtime/trained_model_lab.cpp
)

target_link_libraries(
    trained_model_lab PRIVATE tinyai_labs
)