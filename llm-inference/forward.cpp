#include "forward.h"
#include <stdexcept>
#include <format>
#include <cmath>
#include <iostream>
#include <numbers>
#include "loader.h"
#include <chrono>
#include <cassert>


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

Tensor embed_cached(int id, const Tensor& wte, const Tensor& wpe, const Config& cfg, std::size_t pos) {
    size_t n_embd = cfg.n_embd;
    Tensor out;
    out.shape = {1, n_embd};
    out.data.resize(n_embd);

    if (id < 0) throw std::runtime_error("negative token id");
    size_t row = static_cast<size_t>(id);
    if (row >= cfg.vocab) throw std::runtime_error("token id out of range");
    if (pos >= cfg.n_ctx) throw std::runtime_error("position is too great");

    for (size_t j = 0; j < n_embd ; j++) {
        out.data[j] = wte.data[row * n_embd + j] + wpe.data[pos * n_embd + j];
    }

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

    for(size_t o = 0; o < n_out; o++) {
        float init = b.data[o];
        for(size_t t = 0; t < T; t++) {
            out.data[t * n_out + o] = init; 
        }
    }

    // out[t][o] = b[o] + sum over i of x[t][i] * W[i][o]
    for(size_t t = 0; t < T; t++) {
        for(size_t i = 0; i < n_in; i++) {
            for(size_t o = 0; o < n_out; o++) {
                out.data[t * n_out + o] += x.data[t * n_in + i] * W.data[i * n_out + o];
            }
        }
    }

    return out;
}

    // for(size_t t = 0; t < T; t++) {
    //     for(size_t o = 0; o < n_out; o++) {
    //         float sum = b.data[o];
    //         for(size_t i = 0; i < n_in; i++) {
    //             sum +=  x.data[t * n_in + i] * W.data[i * n_out + o];
    //         }
    //         out.data[t * n_out + o] = sum;
    //     }
    // }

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

    float sqrt_2_div_pi = std::sqrt(2 / std::numbers::pi_v<float>);
    for (size_t i = 0; i < n; i++) {
        float x_i = x.data[i];
        out.data[i] = 0.5 * x_i * (1 + std::tanh(sqrt_2_div_pi * (x_i + 0.044715 * x_i * x_i * x_i)));
    }

    return out;
}

Tensor block(const Tensor& x, const std::unordered_map<std::string, Tensor>& weights, size_t layer, const Config& cfg) {
    std::string p = std::format("h.{}.", layer);

    // Layer norm 1
    const Tensor& ln1_g = get(weights, p + "ln_1.weight");
    const Tensor& ln1_b = get(weights, p + "ln_1.bias");
    Tensor h = layer_norm(x, ln1_g, ln1_b, cfg);

    // Attention
    const Tensor& attn_W = get(weights, p + "attn.c_attn.weight");
    const Tensor& attn_b = get(weights, p + "attn.c_attn.bias");
    Tensor qkv = linear(h, attn_W, attn_b);
    Tensor a = attention(qkv, cfg);

    const Tensor& aproj_W = get(weights, p + "attn.c_proj.weight");
    const Tensor& aproj_b = get(weights, p + "attn.c_proj.bias");
    Tensor a_proj = linear(a, aproj_W, aproj_b);

    // Add 1 + Layer norm 2
    Tensor x1 = res_add(x, a_proj);

    const Tensor& ln2_g = get(weights, p + "ln_2.weight");
    const Tensor& ln2_b = get(weights, p + "ln_2.bias");
    Tensor h2 = layer_norm(x1, ln2_g, ln2_b, cfg);

    // MLP
    const Tensor& fc_W = get(weights, p + "mlp.c_fc.weight");
    const Tensor& fc_b = get(weights, p + "mlp.c_fc.bias");
    Tensor m1 = linear(h2, fc_W, fc_b);

    Tensor m2 = gelu(m1);

    const Tensor& mproj_W = get(weights, p + "mlp.c_proj.weight");
    const Tensor& mproj_b = get(weights, p + "mlp.c_proj.bias");
    Tensor m3 = linear(m2, mproj_W, mproj_b);

    // Add 2
    return res_add(x1, m3);
}

Tensor forward(const std::vector<int>& tokens, const std::unordered_map<std::string, Tensor>& weights, const Config& cfg) {
    const Tensor& wte = get(weights, "wte.weight");
    const Tensor& wpe = get(weights, "wpe.weight");
    Tensor x = embed(tokens, wte, wpe, cfg);

    for (size_t i = 0; i < cfg.n_layer; i++) {
        x = block(x, weights, i, cfg);
    }

    const Tensor& lnf_g = get(weights, "ln_f.weight");
    const Tensor& lnf_b = get(weights, "ln_f.bias");
    x = layer_norm(x, lnf_g, lnf_b, cfg); 
    return logits(x, wte, cfg);
}

Tensor logits(const Tensor& x_final, const Tensor& wte, const Config& cfg) {
    size_t n = cfg.n_embd;
    size_t T = x_final.data.size() / n;
    size_t vocab = cfg.vocab;
    Tensor out;
    out.shape = {T, vocab};
    out.data.assign(T * vocab, 0.0f);

    assert(n % unroll == 0);
    auto start = std::chrono::steady_clock::now();

    for(size_t t = 0; t < T; t++) {
        #pragma omp parallel for num_threads(16)
        for(size_t v = 0; v < vocab; v++) {
            float arr[unroll] = {0.0f};
            float sum = 0.0f;
            for(size_t j = 0; j < n / unroll; j++) {
                for(size_t u = 0; u < unroll; u++) {
                    arr[u] += x_final.data[t*n + j*unroll + u] * wte.data[v*n + j*unroll + u];
                }
            }
            for(size_t i = 0; i < unroll; i++) sum += arr[i];
            out.data[t*vocab + v] = sum;
        }
    }

    auto end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double>(end - start).count() * 1000;
    logits_mseconds += ms;

    return out;
}

Tensor attention_cached(const Tensor& qkv, const Config& cfg, size_t layer, KVCache& cache) {
    size_t n =        cfg.n_embd;
    size_t H =        cfg.n_head;
    size_t d =    cfg.head_dim();
    size_t T = cache.count() + 1; // cache.advance() has not been run
    float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
    Tensor out;
    out.shape = {1, n};
    out.data.assign(n, 0.0f);
    std::vector<float> scores(T);

    const float* q = qkv.data.data();
    for (size_t h = 0; h < H; h++) {
        const float* q_h = q + h * d;
        for (size_t i = 0; i < T; i++) {
            const float* k = cache.access_key(layer, i,h);
            float dot = 0.0f;
            for (size_t c = 0; c < d; c++) {
                dot += q_h[c] * k[c];
            }
            scores[i] = dot * inv_sqrt_d;
        }

       float m = scores[0];
        for (size_t j = 0; j < T; j++)
            m = std::max(m, scores[j]);


        float total = 0.0f;
        for (size_t j = 0; j < T; j++) {
            scores[j] = std::exp(scores[j] - m);
            total += scores[j];
        }

        for (size_t j = 0; j < T; j++)
            scores[j] /= total;

        for (size_t j = 0; j < T; j++) {
            const float* v = cache.access_val(layer, j, h);                
            // out[i][h*d + c] = sum over j <= i of p[i][j] * v[j][h*d + c]
            for (size_t c = 0; c < d; c++) {
                out.data[h*d + c] += scores[j] * v[c];
            }
        }
    }

    return out;
}

Tensor block_cached(const Tensor& x, const std::unordered_map<std::string, Tensor>& weights, size_t layer, const Config& cfg, KVCache& cache) {
    std::string p = std::format("h.{}.", layer);

    // Layer norm 1
    const Tensor& ln1_g = get(weights, p + "ln_1.weight");
    const Tensor& ln1_b = get(weights, p + "ln_1.bias");
    Tensor h = layer_norm(x, ln1_g, ln1_b, cfg);

    // Attention
    const Tensor& attn_W = get(weights, p + "attn.c_attn.weight");
    const Tensor& attn_b = get(weights, p + "attn.c_attn.bias");
    Tensor qkv = linear(h, attn_W, attn_b);

    float* k = &qkv.data[cfg.n_embd];
    float* v = &qkv.data[2 * cfg.n_embd];

    cache.store(layer, k, v);
    Tensor a = attention_cached(qkv, cfg, layer, cache);

    const Tensor& aproj_W = get(weights, p + "attn.c_proj.weight");
    const Tensor& aproj_b = get(weights, p + "attn.c_proj.bias");
    Tensor a_proj = linear(a, aproj_W, aproj_b);

    // Add 1 + Layer norm 2
    Tensor x1 = res_add(x, a_proj);

    const Tensor& ln2_g = get(weights, p + "ln_2.weight");
    const Tensor& ln2_b = get(weights, p + "ln_2.bias");
    Tensor h2 = layer_norm(x1, ln2_g, ln2_b, cfg);

    // MLP
    const Tensor& fc_W = get(weights, p + "mlp.c_fc.weight");
    const Tensor& fc_b = get(weights, p + "mlp.c_fc.bias");
    Tensor m1 = linear(h2, fc_W, fc_b);

    Tensor m2 = gelu(m1);

    const Tensor& mproj_W = get(weights, p + "mlp.c_proj.weight");
    const Tensor& mproj_b = get(weights, p + "mlp.c_proj.bias");
    Tensor m3 = linear(m2, mproj_W, mproj_b);

    // Add 2
    return res_add(x1, m3);
}

Tensor forward_cached(const std::vector<int>& tokens, const std::unordered_map<std::string, Tensor>& weights, 
                      const Config& cfg, KVCache& cache) {  
    const Tensor& wte = get(weights, "wte.weight"); 
    const Tensor& wpe = get(weights, "wpe.weight");
    int token = tokens.back();
    Tensor x = embed_cached(token, wte, wpe, cfg, cache.count());
    

    for (size_t i = 0; i < cfg.n_layer; i++) {
        x = block_cached(x, weights, i, cfg, cache);
    }

    cache.advance();
    const Tensor& lnf_g = get(weights, "ln_f.weight");
    const Tensor& lnf_b = get(weights, "ln_f.bias");
    x = layer_norm(x, lnf_g, lnf_b, cfg); 
    logits_calls += 1;
    return logits(x, wte, cfg);
}
