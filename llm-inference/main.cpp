#include <iostream>
#include <iomanip>
#include "loader.h"
#include "config.h"
#include "forward.h"
#include "check.h"
#include <vector>

void block_0() {
    
    return;
}

// Hardcoded tokens for test prompt "test 1 2 3"
std::vector<int> tokens = {9288, 352, 362, 513};


int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <file.safetensors>\n";
        return 1;
    }

    try {
        auto weights = load_safetensors(argv[1]);
        auto ref = load_safetensors(argv[2]);
        std::cout << "loaded " << weights.size() << " tensors\n";
        const Tensor& wte = get(weights, "wte.weight");
        const Tensor& wpe = get(weights, "wpe.weight");

        // Test initial embeddings
        Config cfg;
        Tensor x = embed(tokens, wte, wpe, cfg);
        check("embed", x, ref.at("transformer.drop"), 1e-5f);

        // Test first layer norm
        const Tensor& gamma = get(weights, "h.0.ln_1.weight");
        const Tensor& beta =  get(weights, "h.0.ln_1.bias");
        Tensor h = layer_norm(x, gamma, beta, cfg);
        check("h.0.ln_1", h, get(ref, "transformer.h.0.ln_1"), 1e-4f);

        // First linear layer
        const Tensor& W = get(weights, "h.0.attn.c_attn.weight");
        const Tensor& b = get(weights, "h.0.attn.c_attn.bias");
        Tensor qkv = linear(h, W, b);
        check("h.0.attn.c_attn", qkv, get(ref, "transformer.h.0.attn.c_attn"), 1e-4f);

        // First attention layer
        Tensor a = attention(qkv, cfg);
        Tensor a_proj = linear(a, get(weights, "h.0.attn.c_proj.weight"),
                                  get(weights, "h.0.attn.c_proj.bias"));
        check("h.0.attn.c_proj", a_proj, get(ref, "transformer.h.0.attn.c_proj"), 1e-4f);

        // First add layer + second layer norm
        Tensor x1 = res_add(x, a_proj);
        Tensor h2 = layer_norm(x1, get(weights, "h.0.ln_2.weight"),
                                   get(weights, "h.0.ln_2.bias"), cfg);
        check("h.0.ln_2", h2, get(ref, "transformer.h.0.ln_2"), 1e-4f);

        // First mlp layer
        Tensor m1 = linear(h2, get(weights, "h.0.mlp.c_fc.weight"),
                               get(weights, "h.0.mlp.c_fc.bias"));
        check("h.0.mlp.c_fc", m1, get(ref, "transformer.h.0.mlp.c_fc"), 1e-4f);

        Tensor m2 = gelu(m1);
        check("h.0.mlp.act", m2, get(ref, "transformer.h.0.mlp.act"), 1e-4f);

        Tensor m3 = linear(m2, get(weights, "h.0.mlp.c_proj.weight"),
                               get(weights, "h.0.mlp.c_proj.bias"));
        check("h.0.mlp.c_proj", m3, get(ref, "transformer.h.0.mlp.c_proj"), 1e-4f);

        // Second add
        Tensor x2 = res_add(x1, m3);
        check("h.0", x2, get(ref, "transformer.h.0"), 1e-4f);

    } catch(const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    

}