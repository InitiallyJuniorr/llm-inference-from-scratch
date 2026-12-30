cmake_minimum_required(VERSION 3.28)
project(engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
option(SANITIZE "Build with sanitizers" OFF)
option(ENGINE_CUDA "Build the GPU code" ON)
find_package(OpenMP REQUIRED)

# ---- CPU library: every .cpp except main.cpp ----
add_library(engine_cpu
  forward.cpp
  kvcache.cpp
  generate.cpp
  loader.cpp
  check.cpp
  ops_cpu.cpp        # the cpu:: wrappers for the tests
)
target_include_directories(engine_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(engine_cpu PRIVATE OpenMP::OpenMP_CXX)

# ---- The program itself ----
add_executable(engine main.cpp)
target_link_libraries(engine PRIVATE engine_cpu)

# ---- CPU flags: never reach nvcc ----
foreach(t engine_cpu engine)
  target_compile_options(${t} PRIVATE -Wall -Wextra -Wno-dangling-reference)
  if(SANITIZE)
    target_compile_options(${t} PRIVATE -fsanitize=address,undefined)
    target_link_options(${t} PUBLIC -fsanitize=address,undefined)
  else()
    target_compile_options(${t} PRIVATE -O3 -march=native)
  endif()
endforeach()

# ---- GPU library and tests ----
if(ENGINE_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES 120)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(engine_gpu ops_gpu.cu)
  target_include_directories(engine_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(engine_gpu PUBLIC CUDA::cudart_static)
  target_compile_options(engine_gpu PRIVATE
    -lineinfo
    "SHELL:-Xptxas --warn-on-double-precision-use")
  target_link_libraries(engine PRIVATE engine_gpu)

  add_executable(test_elementwise tests/test_elementwise.cpp)
  target_link_libraries(test_elementwise PRIVATE engine_cpu engine_gpu)

  add_executable(test_linear tests/test_linear.cpp)
  target_link_libraries(test_linear PRIVATE engine_gpu)

  add_executable(test_norm_embed tests/test_norm_embed.cpp)
  target_link_libraries(test_norm_embed PRIVATE engine_gpu)

  add_executable(test_attention tests/test_attention.cpp)
  target_link_libraries(test_attention PRIVATE engine_gpu)

  add_library(engine_forward_gpu forward_gpu.cpp)
  target_link_libraries(engine_forward_gpu PUBLIC engine_cpu engine_gpu)
  target_link_libraries(engine PRIVATE engine_forward_gpu)

  add_executable(test_forward tests/test_forward.cpp)
  target_link_libraries(test_forward PRIVATE engine_forward_gpu)
endif()