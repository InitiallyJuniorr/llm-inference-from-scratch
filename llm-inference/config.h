#pragma once
#include <cstddef>

struct Config {
    size_t n_layer = 12;    // transformer blocks
    size_t n_head = 12;     // attention heads per block
    size_t n_embd = 768;    // width of each token's vector
    size_t vocab = 50257;   // tokens in the vocab
    size_t n_ctx = 1024;    // maximum sequence length
    float ln_eps = 1e-5f;   // layer norm epsilon
    int eos_token = 50256;  // selected token generation

    size_t head_dim() const { return n_embd / n_head; } // 64
    size_t mlp_dim() const  { return 4 * n_embd;}      // 3072
};