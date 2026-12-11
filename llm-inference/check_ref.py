""" Ensures reference.safetensors is valid """
from safetensors.torch import load_file
from transformers import GPT2Tokenizer
ref = load_file("reference.safetensors")

for name, t in ref.items():
    print(name, tuple(t.shape), t.dtype)

next_id = ref["logits"][0, -1].argmax()
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
