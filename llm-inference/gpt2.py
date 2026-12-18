from transformers import GPT2LMHeadModel, GPT2Tokenizer
from safetensors.torch import save_file
import torch
import sys


results = {}

# Creates hook to output different response in different results key
def make_hook(name):
    def hook(module, inputs, output):
        if isinstance(output, tuple):
            output = output[0]
        if isinstance(output, torch.Tensor):
            results[name] = output
    return hook


if __name__ == "__main__":
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager")
    model.eval()

    prompt = " ".join(sys.argv[1:])
    print(prompt)

    # Tokenizes prompt -- returns tensor
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids


    results = {}

    for name, module in model.named_modules():
        module.register_forward_hook(make_hook(name))

    with torch.no_grad():
        predictions = model(input_ids, output_attentions=True)

    results["input-ids"] = input_ids
    results["logits"] = predictions.logits

    for key, value in results.items():
        value = value.detach().clone().contiguous()
        if key != "input-ids":
            value = value.float()
        results[key] = value

    print("Saving reference.safetensors")
    save_file(results, "safetensors/reference.safetensors")
