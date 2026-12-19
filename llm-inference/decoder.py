import sys
from transformers import GPT2Tokenizer

tok = GPT2Tokenizer.from_pretrained("gpt2")

if len(sys.argv) > 1:
    ids = [int(s) for s in sys.argv[1:]]
else:
    ids = [int(s) for s in sys.stdin.read().split()]

print(tok.decode(ids))