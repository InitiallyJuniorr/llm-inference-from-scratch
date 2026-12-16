#include "forward.h"
#include <stdexcept>
#include <format>
#include <cmath>

Tensor embed(const std::vector<int>& ids, const Tensor& wte, const Tensor& wpe, const Config& cfg) {
    size_t T = ids.size();
    if (T > cfg.n_ctx) {
        throw std::runtime_error(std::format("{} length prompt exceeds context length", T));
    }

    size_t n_embd = cfg.n_embd;
    Tensor out;
    out.shape = {T, n_embd};
    out.data.resize(T * n_embd);

    for(size_t t = 0; t < T; t++) {
        if (ids[t] < 0) throw std::runtime_error("negative token id");

        size_t row = static_cast<size_t>(ids[t]);

        if (row >= cfg.vocab) throw std::runtime_error("token id out of range");

        for (size_t j = 0; j < n_embd ; j++) {
            out.data[t * n_embd + j] = wte.data[row * n_embd + j] + wpe.data[t * n_embd + j];
        }
    }

    // out[t] = wte[ids[t]] + wpe[t], shape T * n_embd
    return out;
}

Tensor layer_norm(const Tensor& x, const Tensor& gamma, const Tensor& beta, const Config& cfg) {
    size_t n = cfg.n_embd;
    Tensor out;
    out.shape = x.shape;
    out.data.resize(x.data.size());

    for(size_t t = 0; t < x.shape[0] ;t++) {
        float mean = 0.0f;
        for (size_t j = 0; j < n; j++) {
            float val = x.data[t * n + j];
            mean += val;
        }
        mean /= n;
        float var = 0.0f;
        for (size_t j = 0; j < n; j++) {
            float val = x.data[t * n + j] - mean;
            var += (val) * val;
        }
        var /= n;
        float scale = 1 / std::sqrt(var + cfg.ln_eps);
        for (size_t j = 0; j < n; j++) {
            out.data[t*n + j] = (x.data[t*n + j] - mean) * scale * gamma.data[j] + beta.data[j];
        }
    }

    return out;
}



