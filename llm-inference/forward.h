#pragma once
#include "tensor.h"
#include "config.h"

Tensor embed(const std::vector<int>& ids, const Tensor& wte, const Tensor& wpe, const Config& cfg);
Tensor layer_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta, const Config& cfg);
Tensor linear(const Tensor& x, const Tensor& W, const Tensor& b);
Tensor attention(const Tensor& qkv, const Config& cfg);
Tensor res_add(const Tensor& x, const Tensor& a_proj);
Tensor gelu(const Tensor& x);
Tensor block(const Tensor& x, const std::unordered_map<std::string, Tensor>& weights, size_t layer, const Config& cfg);
Tensor forward(const std::vector<int>& tokens, const std::unordered_map<std::string, Tensor>& weights, const Config& cfg);
Tensor logits(const Tensor& hf, const Tensor& wte, const Config& cfg);