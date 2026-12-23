#pragma once
#include <vector> 
#include "tensor.h"
#include "config.h"
#include <cstddef>
#include <algorithm>

class KVCache {
    public:
        explicit KVCache(const Config& cfg);
        const float* access_key(size_t layer, size_t token, size_t head) const;
        const float* access_val(size_t layer, size_t token, size_t head) const;
        size_t offset(size_t layer, size_t token, size_t head) const;
        void store(size_t layer, const float* k, const float* v);
        void advance();
        size_t count() const { return len_; }
        void reset()         { len_ = 0;    }


    private:
        size_t n_layer;
        size_t n_ctx;  
        size_t n_embd;
        size_t n_head;
        size_t head_dim;
        size_t len_;           // num of tokens stores so far
        std::vector<float> keys_;
        std::vector<float> vals_;
};