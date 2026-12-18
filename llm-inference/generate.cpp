#include "generate.h"
#include "forward.h"
#include <stdexcept>
#include <format>
#include <algorithm>
#include <limits>

std::vector<int> generate(const std::vector<std::string>& s_tokens, const std::unordered_map<std::string, Tensor>& weights,
                        const Config& cfg) {
    if (s_tokens.size() <= 1) {
        return {};
    }
    
    // Last el is max_new
    size_t T = s_tokens.size() - 1;
    size_t vocab = cfg.vocab;
    std::vector<int> tokens;
    std::size_t p;

    // Last input is maximum generated tokens
    std::size_t max_new = std::stoi(s_tokens.back(), &p);
    if(p != s_tokens.back().size()) {
        throw std::runtime_error(std::format("Input token {} does not contain only integers", s_tokens.back()));
    }
    
    // Upper bound number of max tokens
    size_t T_max = std::min(T + max_new, cfg.n_ctx);
    tokens.reserve(T_max);

    // Change cmdline tokens str -> int
    int tok;
    std::string s;
    for (size_t t = 0; t < T; t++) {
        s = s_tokens[t];
        tok = std::stoi(s, &p);
        if(p != s.size()) {
            throw std::runtime_error(std::format("Input token {} does not contain only integers", s));
        }
        tokens.push_back(tok);
    }

    Tensor logits;
    for (size_t i = 0; i < (T_max - T); i++) {
        logits = forward(tokens, weights, cfg);
        float max_prob = -std::numeric_limits<float>::infinity();
        int new_tok = 0;

        // Select best token
        for(size_t j = 0; j < vocab; j++) {
            float prob = logits.data[(tokens.size() - 1) * vocab + j];
            if(prob > max_prob) {
                max_prob = prob;
                new_tok = j; 
            }
        }

        if (new_tok == cfg.eos_token) break;
        tokens.push_back(new_tok);
    }

    return tokens;
}


