#!/bin/bash
# One-time setup for a fresh machine: build tools, Python packages,
# json.hpp, GPT-2 weights, and the reference file.
set -euo pipefail

echo "== Installing build tools (asks for your password) =="
sudo apt update
sudo apt install -y build-essential cmake python3-venv python3-pip wget

GCC_MAJOR=$(g++ -dumpversion | cut -d. -f1)
if [ "$GCC_MAJOR" -lt 13 ]; then
    echo "WARNING: g++ $GCC_MAJOR found. std::format needs g++ 13 or newer."
fi

echo "== Setting up the Python environment in .venv =="
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip
pip install torch transformers safetensors huggingface_hub

echo "== Fetching json.hpp if missing =="
if [ ! -f json.hpp ]; then
    wget -q https://github.com/nlohmann/json/releases/latest/download/json.hpp
fi

echo "== Downloading GPT-2 weights =="
mkdir -p safetensors
if [ ! -f safetensors/model.safetensors ]; then
    python -c "from huggingface_hub import hf_hub_download; \
hf_hub_download('gpt2', 'model.safetensors', local_dir='safetensors')"
fi

echo "== Regenerating the reference file =="
if [ -f gpt2.py ]; then
    python gpt2.py
else
    echo "gpt2.py not found; run your generator script by hand."
fi

echo "Done. Activate Python later with: source .venv/bin/activate"