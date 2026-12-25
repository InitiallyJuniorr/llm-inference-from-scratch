#!/bin/bash
set -euo pipefail
source .venv/bin/activate

python3 encoder.py "$(cat prompt.txt)" > ids.txt
./build-release/engine safetensors/model.safetensors safetensors/reference.safetensors \
  $(cat ids.txt) --max-new 20 | python3 decoder.py > output.txt


echo "PROMPT: "
cat prompt.txt && echo
echo "RESPONSE: "
cat output.txt