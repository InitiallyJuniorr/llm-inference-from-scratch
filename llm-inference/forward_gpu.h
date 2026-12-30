#pragma once
#include <string>
#include <unordered_map>
#include <vector>
#include "config.h"
#include "tensor.h"

// struct generated to detect differences in CPU vs GPU runs
struct Trace;

struct GpuLayer {
    float* d_ln1_g   = nullptr;    // ln_1.weight           768
    float* d_ln1_b   = nullptr;    // ln_1.bias             768
    float* d_attn_W  = nullptr;    // attn.c_attn.weight    768 x 2304
    float* d_attn_b  = nullptr;    // attn.c_attn.bias      2304
    float* d_aproj_W = nullptr;    // attn.c_proj.weight    768 x 768
    float* d_aproj_b = nullptr;    // attn.c_proj.bias      768
    float* d_ln2_g   = nullptr;    // ln_2.weight           768
    float* d_ln2_b   = nullptr;    // ln_2.bias             768
    float* d_fc_W    = nullptr;    // mlp.c_fc.weight       768 x 3072
    float* d_fc_b    = nullptr;    // mlp.c_fc.bias         3072
    float* d_mproj_W = nullptr;    // mlp.c_proj.weight     3072 x 768
    float* d_mproj_b = nullptr;    // mlp.c_proj.bias       768
};

// everything needed by gpu at any point
struct GpuEngine {
    // Weights
    float* d_wte   = nullptr;      // wte.weight            50257 x 768
    float* d_wpe   = nullptr;      // wpe.weight            1024 x 768
    float* d_lnf_g = nullptr;      // ln_f.weight           768
    float* d_lnf_b = nullptr;      // ln_f.bias             768
    std::vector<GpuLayer> layers;  // resized to n_layer in gpu_setup

    // Key and value cache
    float* d_keys = nullptr;       // 12 x 1024 x 768
    float* d_vals = nullptr;       // 12 x 1024 x 768
    int len = 0;                   // tokens stored so far = position of the next one

    // Work buffers, shared by all layers
    float* d_x      = nullptr;     // the vector that runs through the model   768
    float* d_a      = nullptr;     // layer_norm output                        768
    float* d_qkv    = nullptr;     // c_attn output                            2304
    float* d_scores = nullptr;     // scores, then softmax weights             12 x 1024
    float* d_attn   = nullptr;     // weighted_sum output                      768
    float* d_m      = nullptr;     // c_fc output, then gelu                   3072
    float* d_c      = nullptr;     // output of both c_proj                    768
    float* d_logits = nullptr;     //                                          50257
};

// allocates all arrays on device
void gpu_setup(GpuEngine& g, const std::unordered_map<std::string, Tensor>& weights, const Config& cfg);
float* to_gpu(const Tensor& t);

// deallocates all arrays on device
void gpu_free(GpuEngine& g);

Tensor forward_gpu(int token, GpuEngine& g, const Config& cfg, Trace* trace = nullptr);
