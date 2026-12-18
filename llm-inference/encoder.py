import sys
from transformers import GPT2Tokenizer

if len(sys.argv) < 2:
    sys.exit("usage: python encode.py <prompt text>")

tok = GPT2Tokenizer.from_pretrained("gpt2")
prompt = " ".join(sys.argv[1:])
print(*tok.encode(prompt))