cmake_minimum_required(VERSION 3.20)

project(CardputerAILab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


# ========================================
# 1. 실제 추론 엔진 라이브러리
# ========================================

add_library(tinyai STATIC

    inference_core/operators.cpp

    inference_core/memory/memory_arena.cpp

    inference_core/profiles/hardware_profile.cpp

    inference_core/math/vector_ops.cpp
    inference_core/math/matrix_ops.cpp
    inference_core/math/activation_ops.cpp

    inference_core/nn/neuron.cpp
)

target_include_directories(tinyai PUBLIC
    inference_core
)


# ========================================
# 2. 공통 실습 및 검증 라이브러리
# ========================================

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
)

target_include_directories(tinyai_labs PUBLIC
    tests
)

target_link_libraries(tinyai_labs PUBLIC
    tinyai
)


# ========================================
# 3. Windows 실행 프로그램
# ========================================

add_executable(host_runtime
    host_runtime/main.cpp
)

target_link_libraries(host_runtime PRIVATE
    tinyai_labs
)