import sys
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

*ids, n = map(int, sys.argv[1:])

tok = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").eval()

out = model.generate(torch.tensor([ids]), max_new_tokens=n,
                     do_sample=False, pad_token_id=50256)

print(*out[0].tolist(), sep="\n")
print(repr(tok.decode(out[0])), file=sys.stderr)