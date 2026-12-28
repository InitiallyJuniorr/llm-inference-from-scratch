cmake_minimum_required(VERSION 3.28)
project(engine CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default to an optimized build if none is given on the command line
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(SANITIZE "Build with AddressSanitizer" OFF)

add_executable(engine main.cpp loader.cpp check.cpp forward.cpp generate.cpp kvcache.cpp)
find_package(OpenMP REQUIRED)
target_link_libraries(engine PRIVATE OpenMP::OpenMP_CXX)
target_compile_options(engine PRIVATE -Wall -Wextra -Wno-dangling-reference)

if(SANITIZE)
  target_compile_options(engine PRIVATE -fsanitize=address -fno-omit-frame-pointer)
  target_link_options(engine PRIVATE -fsanitize=address)
else()
  target_compile_options(engine PRIVATE -O3 -march=native)
endif()
