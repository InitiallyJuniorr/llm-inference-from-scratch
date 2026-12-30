#include "forward_gpu.h"
#include <format>
#include "loader.h"
#include "cuda_check.h"
#include "ops.h"

float* to_gpu(const Tensor& t) {
    const std::size_t bytes = sizeof(float) * t.data.size();
    float* d_f = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f, bytes));
    CUDA_CHECK(cudaMemcpy(d_f, t.data.data(), bytes, cudaMemcpyHostToDevice));
    return d_f;
}


void gpu_setup(GpuEngine& g, const std::unordered_map<std::string, Tensor>& weights, const Config& cfg) {
    // weights on device
    g.d_wte = to_gpu(get(weights, "wte.weight")); 
    g.d_wpe = to_gpu(get(weights, "wpe.weight"));
    g.d_lnf_g = to_gpu(get(weights, "ln_f.weight"));
    g.d_lnf_b = to_gpu(get(weights, "ln_f.bias"));

    g.layers.resize(cfg.n_layer);
    for(int l = 0; l < cfg.n_layer; ++l) {
        std::string p = std::format("h.{}.", l);
        GpuLayer& L = g.layers[l];

        L.d_ln1_g = to_gpu(get(weights, p + "ln_1.weight"));
        L.d_ln1_b = to_gpu(get(weights, p + "ln_1.bias"));
        L.d_attn_W = to_gpu(get(weights, p + "attn.c_attn.weight"));
        L.d_attn_b = to_gpu(get(weights, p + "attn.c_attn.bias"));
        L.d_aproj_W = to_gpu(get(weights, p + "attn.c_proj.weight"));
        L.d_aproj_b = to_gpu(get(weights, p + "attn.c_proj.bias"));
        L.d_ln2_g = to_gpu(get(weights, p + "ln_2.weight"));
        L.d_ln2_b = to_gpu(get(weights, p + "ln_2.bias"));
        L.d_fc_W = to_gpu(get(weights, p + "mlp.c_fc.weight"));
        L.d_fc_b = to_gpu(get(weights, p + "mlp.c_fc.bias"));
        L.d_mproj_W = to_gpu(get(weights, p + "mlp.c_proj.weight"));
        L.d_mproj_b = to_gpu(get(weights, p + "mlp.c_proj.bias"));    
    }

    // kvcache on device
    const std::size_t cache_bytes = cfg.n_layer * cfg.n_ctx * cfg.n_embd * sizeof(float);
    CUDA_CHECK(cudaMalloc(&g.d_keys, cache_bytes));
    CUDA_CHECK(cudaMalloc(&g.d_vals, cache_bytes));
    g.len = 0;

    // Work buffers, shared by all layers
    CUDA_CHECK(cudaMalloc(&g.d_x, cfg.n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.d_a, cfg.n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.d_qkv, 3 * cfg.n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.d_scores, cfg.n_head * cfg.n_ctx * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.d_attn, cfg.n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.d_m, 4 * cfg.n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.d_c, cfg.n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g.d_logits, cfg.vocab * sizeof(float)));
}

void gpu_free(GpuEngine& g){
    // weights on device
    cudaFree(g.d_wte);  
    cudaFree(g.d_wpe); 
    cudaFree(g.d_lnf_g); 
    cudaFree(g.d_lnf_b); 

    for(int l = 0; l < g.layers.size(); ++l) {
        GpuLayer& L = g.layers[l];

        cudaFree(L.d_ln1_g);
        cudaFree(L.d_ln1_b);
        cudaFree(L.d_attn_W);
        cudaFree(L.d_attn_b);
        cudaFree(L.d_aproj_W);
        cudaFree(L.d_aproj_b); 
        cudaFree(L.d_ln2_g);
        cudaFree(L.d_ln2_b); 
        cudaFree(L.d_fc_W);
        cudaFree(L.d_fc_b);
        cudaFree(L.d_mproj_W); 
        cudaFree(L.d_mproj_b);  
    }

    // kvcache on device
    CUDA_CHECK(cudaFree(g.d_keys));
    CUDA_CHECK(cudaFree(g.d_vals));
    g.len = 0;

    // Work buffers, shared by all layers
    CUDA_CHECK(cudaFree(g.d_x));
    CUDA_CHECK(cudaFree(g.d_a));
    CUDA_CHECK(cudaFree(g.d_qkv));
    CUDA_CHECK(cudaFree(g.d_scores));
    CUDA_CHECK(cudaFree(g.d_attn));
    CUDA_CHECK(cudaFree(g.d_m));
    CUDA_CHECK(cudaFree(g.d_c));
    CUDA_CHECK(cudaFree(g.d_logits));
}

static void block_gpu(GpuEngine& g, size_t layer, const Config& cfg, Trace* trace) {
    const GpuLayer& L = g.layers[layer];
    // ln1
    gpu::layer_norm(g.d_x, L.d_ln1_g, L.d_ln1_b, g.d_a,cfg.n_embd);
    gpu::linear(g.d_a, L.d_attn_W, L.d_attn_b, g.d_qkv, cfg.n_embd, 3 * cfg.n_embd);

    // attention - 4 seperate calls
    const size_t offset = layer * cfg.n_ctx * cfg.n_embd;
    const int n = g.len + 1;
    gpu::store_kv(g.d_qkv, g.d_keys + offset ,g.d_vals + offset, g.len , cfg.n_embd);
    gpu::scores(g.d_qkv, g.d_keys + offset, g.d_scores, n, cfg.n_head, cfg.n_embd);
    gpu::softmax(g.d_scores, n, cfg.n_head);
    gpu::weighted_sum(g.d_scores, g.d_vals + offset, g.d_attn, n, cfg.n_head, cfg.n_embd);

    // project a
    gpu::linear(g.d_attn, L.d_aproj_W, L.d_aproj_b, g.d_c, cfg.n_embd, cfg.n_embd);

    // add1 + ln2
    gpu::add(g.d_x, g.d_c, cfg.n_embd);
    gpu::layer_norm(g.d_x, L.d_ln2_g, L.d_ln2_b, g.d_a, cfg.n_embd);

    // mlp
    gpu::linear(g.d_a, L.d_fc_W, L.d_fc_b, g.d_m, cfg.n_embd, cfg.mlp_dim());
    gpu::gelu(g.d_m, cfg.mlp_dim());
    gpu::linear(g.d_m, L.d_mproj_W, L.d_mproj_b, g.d_c, cfg.mlp_dim(), cfg.n_embd);

    // add 2
    gpu::add(g.d_x, g.d_c, cfg.n_embd);
}

Tensor forward_gpu(int token, GpuEngine& g, const Config& cfg, Trace* trace){
    gpu::embed(token, g.len, g.d_wte, g.d_wpe, g.d_x, cfg.n_embd);

    // run through all 12 layers
    for(int i = 0; i < cfg.n_layer; ++i) block_gpu(g, i, cfg, trace);

    gpu::layer_norm(g.d_x, g.d_lnf_g, g.d_lnf_b, g.d_a, cfg.n_embd);
    gpu::logits(g.d_a, g.d_wte, g.d_logits, cfg.n_embd, cfg.vocab);

    Tensor out;
    out.shape = {1, cfg.vocab};
    out.data.resize(cfg.vocab);

    CUDA_CHECK(cudaMemcpy(out.data.data(), g.d_logits, cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost));
    g.len += 1;

    return out;
}

