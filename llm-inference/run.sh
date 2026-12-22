#!/bin/bash
set -e

if [ "${DEBUG:-0}" = "1" ]; then
  dir=build
  flags="-DCMAKE_BUILD_TYPE=Debug -DSANITIZE=ON"
else
  dir=build-release
  flags="-DCMAKE_BUILD_TYPE=RelWithDebInfo"
fi

[ -d "$dir" ] || cmake -S . -B "$dir" $flags
cmake --build "$dir"

"./$dir/engine" safetensors/model.safetensors safetensors/reference.safetensors "$@"