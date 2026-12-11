#!/bin/bash
set -e

[ -d build ] || cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build && ./build/test_run "${1:-safetensors/model.safetensors}"