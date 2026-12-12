#!/bin/bash
set -e

[ -d build ] || cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build && ./build/engine "${1:-safetensors/model.safetensors}" "${2:-safetensors/reference.safetensors}"