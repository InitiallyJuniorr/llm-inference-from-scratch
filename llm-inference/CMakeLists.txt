set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

cmake_minimum_required(VERSION 3.28)
project(engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(engine main.cpp loader.cpp check.cpp forward.cpp generate.cpp kvcache.cpp)
target_compile_options(engine PRIVATE -Wall -Wextra -Wno-dangling-reference -g)
target_link_options(engine PRIVATE -fsanitize=address)
