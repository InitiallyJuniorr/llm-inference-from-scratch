#include "forward.h"
#include <stdexcept>
#include <format>

Tensor embed(const std::vector<int>& ids, const Tensor& wte, const Tensor& wpe, const Config& cfg) {
    // Implementation for embedding tokens
    size_t T = ids.size();
    if (T > cfg.n_ctx) {
        throw std::runtime_error(std::format("{} length prompt exceeds context length", T));
    }

    size_t n_embd = cfg.n_embd;
    Tensor out;
    out.shape = {T, n_embd};
    out.data = std::vector<float>(T * n_embd);

    for(size_t t = 0; t < T; t++) {
        if (ids[t] < 0) throw std::runtime_error("negative token id");

        size_t row = static_cast<size_t>(ids[t]);

        if (row >= cfg.vocab) throw std::runtime_error("token id out of range");

        for (size_t j = 0; j < n_embd ; j++) {
            out.data[t * n_embd + j] = wte.data[row * n_embd + j] + wpe.data[t * n_embd + j];
        }
    }


    return out;
}
