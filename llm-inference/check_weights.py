from safetensors.torch import load_file

w = load_file("safetensors/model.safetensors")
print(len(w), "tensors")
print(w["wte.weight"].shape)
print(w["wte.weight"][0, :3])
print(w["h.11.mlp.c_proj.bias"][:3])