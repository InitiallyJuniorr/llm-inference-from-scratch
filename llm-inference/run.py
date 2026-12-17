import subprocess, sys
from transformers import GPT2Tokenizer

tok = GPT2Tokenizer.from_pretrained("gpt2")
ids = tok.encode(sys.argv[1])

out = subprocess.run(
    ["./build/engine", "model.safetensors", *map(str, ids)],
    capture_output=True, text=True, check=True,
).stdout

print(tok.decode([int(s) for s in out.split()]))