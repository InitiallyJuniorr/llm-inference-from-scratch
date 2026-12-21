#include "kvcache.h"
#include <stdexcept>
#include <cassert>

KVCache::KVCache(const Config& cfg) :
    n_layer(cfg.n_layer),
    n_ctx(cfg.n_ctx),
    n_embd(cfg.n_embd),
    n_head(cfg.n_head),
    len_(0), 
    keys_(n_layer * n_ctx * n_embd , 0.0f),   // max sizes for both k and v
    values_(n_layer * n_ctx * n_embd , 0.0f) {
}

size_t KVCache::offset(size_t layer, size_t token, size_t head) const{
    assert(layer < n_layer);
    assert(token < len_);
    assert(head  < n_head);
    size_t head_dim = n_embd / n_head;

    return (layer * n_ctx * n_embd) + (token * n_embd) + (head * head_dim); 
}

const float* KVCache::access_key(size_t layer, size_t token, size_t head) const {
    return keys_.data() + offset(layer, token, head);   
}

const float* KVCache::access_val(size_t layer, size_t token, size_t head) const {
    return values_.data() + offset(layer, token, head);   
}

void KVCache::advance() {
    assert(len_ < n_ctx);
    len_ += 1;
}