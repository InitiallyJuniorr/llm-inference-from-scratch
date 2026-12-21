#include "kvcache.h"
#include <stdexcept>
#include <cassert>
#include <algorithm>

KVCache::KVCache(const Config& cfg) :
    n_layer(cfg.n_layer),
    n_ctx(cfg.n_ctx),
    n_embd(cfg.n_embd),
    n_head(cfg.n_head),
    len_(0), 
    keys_(n_layer * n_ctx * n_embd , 0.0f),   // max sizes for both k and v
    vals_(n_layer * n_ctx * n_embd , 0.0f) {
}

size_t KVCache::offset(size_t layer, size_t token, size_t head) const{
    assert(token < n_ctx);
    assert(layer < n_layer);
    assert(head < n_head);

    size_t head_dim = n_embd / n_head;

    return (layer * n_ctx * n_embd) + (token * n_embd) + (head * head_dim); 
}

const float* KVCache::access_key(size_t layer, size_t token, size_t head) const {
    assert(token <= len_);

    return keys_.data() + offset(layer, token, head);   
}

const float* KVCache::access_val(size_t layer, size_t token, size_t head) const {
    return vals_.data() + offset(layer, token, head);   
}

void KVCache::advance() {
    assert(len_ < n_ctx);
    len_ += 1;
}

void KVCache::store(size_t layer, const float* k, const float* v) {
    if (len_ >= n_ctx) throw std::runtime_error("KV Cache is full");

    size_t off = offset(layer, len_, 0);
    std::copy_n(k, n_embd, keys_.data() + off);
    std::copy_n(v, n_embd, vals_.data() + off);
}