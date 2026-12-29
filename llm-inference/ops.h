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
}