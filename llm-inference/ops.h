namespace cpu {
void add(float* h_x, const float* h_y, int n);      // x += y
void gelu(float* h_x, int n);                       // in place
}

namespace gpu {                                      // the same, with device pointers
void add(float* d_x, const float* d_y, int n);
void gelu(float* d_x, int n);
}