#include "forward.h"
#include <stdexcept>
#include <format>
#include <cmath>
#include <iostream>
#include <numbers>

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

Tensor linear(const Tensor& x, const Tensor& W, const Tensor& b) {
    size_t n_in =  W.shape[0];
    size_t n_out = W.shape[1];
    size_t T     = x.data.size() / n_in;
    if (W.shape.size() != 2) 
        throw std::runtime_error("linear: must be 2D weights");
    if (x.data.size() % n_in != 0|| b.data.size() != n_out) 
        throw std::runtime_error("linear: size mismatch");

    Tensor out;
    out.shape = {T, n_out};
    out.data.resize(T * n_out);

    // out[t][o] = b[o] + sum over i of x[t][i] + W[i][o]
    for(size_t t = 0; t < T; t++) {
        for(size_t o = 0; o < n_out; o++) {
            float sum = b.data[o];
            for(size_t i = 0; i < n_in; i++) {
                sum +=  x.data[t * n_in + i] * W.data[i * n_out + o];
            }
            out.data[t * n_out + o] = sum;
        }
    }

    return out;
}

Tensor attention(const Tensor& qkv, const Config& cfg) {
    size_t n =      cfg.n_embd;
    size_t H =      cfg.n_head;
    size_t d =  cfg.head_dim();
    size_t T = qkv.data.size() / (3 * n);
    float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
    Tensor out;
    out.shape = {T, n};
    out.data.resize(T * n);
    std::vector<float> scores(T);

    for (size_t h = 0; h < H; h++) {
        for (size_t i = 0; i < T; i++) {
            const float* q = &qkv.data[i * 3*n + h*d];

            for (size_t j = 0; j <= i; j++) {
                const float* k = &qkv.data[j * 3*n + n + h*d];
                float dot = 0.0f;
                for (size_t c = 0; c < d; c++) {
                    dot += q[c] * k[c];
                }
                scores[j] = dot * inv_sqrt_d;
            }

            // softmax over scores[0..i]
            float m = scores[0];
            for (size_t j = 1; j <= i; j++)
                m = std::max(m, scores[j]);


            float total = 0.0f;
            for (size_t j = 0; j <= i; j++) {
                scores[j] = std::exp(scores[j] - m);
                total += scores[j];
            }

            for (size_t j = 0; j <= i; j++)
                scores[j] /= total;

            for (size_t j = 0; j <= i; j++) {
                const float* v = &qkv.data[j * 3*n + 2*n + h*d];
                // out[i][h*d + c] = sum over j <= i of p[i][j] * v[j][h*d + c]
                for (size_t c = 0; c < d; c++) {
                    out.data[i * n + h*d + c] += scores[j] * v[c];
                }
            }
        }
    }


    return out;
}

Tensor res_add(const Tensor& x, const Tensor& y){
    if(x.shape != y.shape || x.data.size() != y.data.size()) 
        throw std::runtime_error("res_add only accepts tensors of equivalent size");

    Tensor out;
    size_t n = x.data.size();
    out.shape = x.shape;
    out.data.resize(n);

    for(size_t i = 0; i < n; i++) {
        out.data[i] = x.data[i] + y.data[i];
    }

    return out;
}

Tensor gelu(const Tensor& x) {
    size_t n = x.data.size();
    Tensor out;
    out.data.resize(x.data.size());
    out.shape = x.shape;

    float sqr_2_div_pi = std::sqrt(2 / std::numbers::pi_v<float>);
    for (size_t i = 0; i < n; i++) {
        float x_i = x.data[i];
        out.data[i] = 0.5 * x_i * (1 + std::tanh(sqr_2_div_pi * (x_i + 0.044715 * x_i * x_i * x_i)));
    }

    return out;
}