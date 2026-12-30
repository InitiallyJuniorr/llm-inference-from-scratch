#include "generate.h"
#include "forward.h"
#include <stdexcept>
#include <format>
#include <algorithm>
#include <limits>
#include <chrono>
#include <iostream>
#include "kvcache.h"
#include "forward_gpu.h"

std::vector<int> generate(std::vector<int> tokens, const std::unordered_map<std::string, Tensor>& weights,
                        const Config& cfg, size_t max_new, bool cached, bool gpu) {
    size_t T = tokens.size();
    if (T == 0)        throw std::runtime_error("empty token vector");
    if (T > cfg.n_ctx) throw std::runtime_error("Token count exceeds max context");

    // Upper bound for max tokens
    size_t T_max = std::min(T + max_new, cfg.n_ctx);
    size_t vocab = cfg.vocab;          
    KVCache cache(cfg);
    GpuEngine g;     
    if (gpu) gpu_setup(g, weights, cfg);                   

    tokens.reserve(T_max);
    auto start = std::chrono::steady_clock::now();

    // Fill in the kache -- forward_cached takes only tokens.back()
    for(size_t i = 0; i < tokens.size() - 1; i++) {
        if (cached == false) break;
        if (gpu) {
            forward_gpu(tokens[i], g, cfg);
        } else {
            std::vector<int> token_ = { tokens[i] };
            Tensor t_ = forward_cached(token_, weights, cfg, cache);
        }
    }

    for (size_t i = 0; i < (T_max - T); i++) {
        Tensor logits = 
            cached ? 
            (gpu ?
            forward_gpu(tokens.back(), g, cfg) : 
            forward_cached(tokens, weights, cfg, cache) ) :
            forward(tokens, weights, cfg);

        // Select best token
        //std::cerr << i << std::endl
        std::size_t size_ = cached ? 1 : tokens.size();
        int new_tok = argmax(logits, size_ ,vocab);
        //std::cerr << i << "1" << std::endl;
        if (new_tok == cfg.eos_token) break;
        tokens.push_back(new_tok);
        //std::cerr << i << "2" << std::endl;
    }
    auto end = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();
    double tok_s = (tokens.size() - T) / seconds;

    std::cerr << tok_s << " tokens/s" << std::endl;
    if (gpu) gpu_free(g);
    return tokens;
}



int parse_token(const std::string& s) {
    int tok;
    std::size_t p;
    try {
            tok = std::stoi(s, &p);
            if(p != s.size()) {
            throw std::runtime_error(std::format("Input token {} does not contain only integers", s));
            }
            if(tok < 0) { 
                throw std::runtime_error("tokens must be positive integer values"); 
            }
            return tok;
        } catch(const std::invalid_argument&) {
            throw std::runtime_error("tokens must be integer values");
        }
}

int argmax(const Tensor& logits , std::size_t size, std::size_t vocab) {
    float val;
    float max_val=-std::numeric_limits<float>::infinity();
    std::size_t max_idx = 0;
    std::size_t start_idx = vocab * (size - 1);
    for(size_t i = 0; i < vocab; i++) {
        // std::cerr << "argmax: " << i << std::endl << start_idx << std::endl;
        // std::cerr << "logits size: " << logits.data.size() << std::endl;
        // std::cerr << "input size:" << size << std::endl;
        val = logits.data[(start_idx) + i];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }

    return max_idx;
}