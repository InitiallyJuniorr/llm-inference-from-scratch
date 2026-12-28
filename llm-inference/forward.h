#pragma once
#include "tensor.h"
#include "config.h"
#include "kvcache.h"

inline double logits_mseconds = 0.0f;
inline int    logits_calls   = 0;
inline constexpr size_t unroll = 16;

Tensor embed(const std::vector<int>& ids, const Tensor& wte, const Tensor& wpe, const Config& cfg);
Tensor embed_cached(int id, const Tensor& wte, const Tensor& wpe, const Config& cfg, std::size_t pos);
Tensor layer_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta, const Config& cfg);
Tensor linear(const Tensor& x, const Tensor& W, const Tensor& b);
Tensor attention(const Tensor& qkv, const Config& cfg);
Tensor res_add(const Tensor& x, const Tensor& a_proj);
Tensor gelu(const Tensor& x);
Tensor block(const Tensor& x, const std::unordered_map<std::string, Tensor>& weights, size_t layer, const Config& cfg);
Tensor forward(const std::vector<int>& tokens, const std::unordered_map<std::string, Tensor>& weights, const Config& cfg);
Tensor logits(const Tensor& hf, const Tensor& wte, const Config& cfg);

Tensor attention_cached(const Tensor& qkv, const Config& cfg, size_t layer, KVCache& cache) ;
Tensor block_cached(const Tensor& x, const std::unordered_map<std::string, Tensor>& weights, 
                   size_t layer, const Config& cfg, KVCache& cache);
Tensor forward_cached(const std::vector<int>& tokens, const std::unordered_map<std::string, Tensor>& weights, 
                      const Config& cfg, KVCache& cache);
