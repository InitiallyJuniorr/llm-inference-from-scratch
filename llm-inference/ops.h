#pragma once

namespace cpu {
void add(float* h_x, const float* h_y, int n);      // x += y
void gelu(float* h_x, int n);                       // in place
}

namespace gpu {                                      // the same, with device pointers
void add(float* d_x, const float* d_y, int n);
void gelu(float* d_x, int n);
void linear(const float* d_x, const float* d_w, const float* d_b, float* d_y,
            int n_in, int n_out);
void logits(const float* d_x, const float* d_wte, float* d_y, int D, int V);
void layer_norm(const float* d_x, const float* d_w, const float* d_b, float* d_y, int D);
void embed(int token, int pos, const float* d_wte, const float* d_wpe, float* d_y, int D);
void store_kv(const float* d_qkv, float* d_keys, float* d_vals, int pos, int D);
void scores(const float* d_qkv, const float* d_keys, float* d_scores, int n, int H, int D);
void softmax(float* d_scores, int n, int H);                      // in place, H rows of n
void weighted_sum(const float* d_weights, const float* d_vals, float* d_y,
                  int n, int H, int D);
}