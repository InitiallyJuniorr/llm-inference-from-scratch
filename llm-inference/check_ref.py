""" Ensures reference.safetensors is valid """
from safetensors.torch import load_file
from transformers import GPT2Tokenizer
ref = load_file("safetensors/reference.safetensors")

# for name, t in ref.items():
#     print(name, tuple(t.shape), t.dtype)

next_id = ref["logits"][0, -1].argmax()
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
# print([k for k in ref.keys() if "id" in k.lower()])
# print("input ids: ", ref["input-ids"])

last = ref["logits"].reshape(-1, 50257)[-1]
pred = last.argmax().item()
print("predicted token:", pred, repr(tokenizer.decode(pred)))