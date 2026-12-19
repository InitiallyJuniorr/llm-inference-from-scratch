#!/bin/bash
set -euo pipefail

python3 encoder.py $(cat "prompt.txt") > ids.txt
./build/engine safetensors/model.safetensors safetensors/reference.safetensors $(cat ids.txt) 20 | python3 decoder.py > output.txt

cat output.txt