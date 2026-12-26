import sys, time
import torch
from transformers import GPT2LMHeadModel

device = sys.argv[1]                      # cpu or cuda
threads = int(sys.argv[2])                # CPU threads, ignored on cuda
*ids, n = map(int, sys.argv[3:])

torch.set_num_threads(threads)
model = GPT2LMHeadModel.from_pretrained("gpt2").eval().to(device)
x = torch.tensor([ids], device=device)

def run(use_cache):
    if device == "cuda": torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        model.generate(x, attention_mask=torch.ones_like(x),
                       max_new_tokens=n, min_new_tokens=n,
                       do_sample=False, use_cache=use_cache, pad_token_id=50256)
    if device == "cuda": torch.cuda.synchronize()
    return n / (time.perf_counter() - start)

for use_cache in (False, True):
    run(use_cache)                        # warm-up, not counted
    best = max(run(use_cache) for _ in range(3))
    print(f"{device} threads={threads} cache={use_cache}: {best:.2f} tokens/s")