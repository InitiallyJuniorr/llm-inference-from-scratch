#include "ops.h"
#include "tensor.h"
#include "forward.h"
#include <algorithm>

void cpu::add(float* h_x, const float* h_y, int n)
{
    Tensor a;
    a.shape = {1, static_cast<size_t>(n)};
    a.data.assign(h_x, h_x + n);

    Tensor b;
    b.shape = {1, static_cast<size_t>(n)};
    b.data.assign(h_y, h_y + n);

    a = res_add(a, b);
    std::copy_n(a.data.data(), n, h_x);
}

void cpu::gelu(float* h_x, int n)
{
    Tensor a;
    a.shape = {1, static_cast<size_t>(n)};
    a.data.assign(h_x, h_x + n);

    a = gelu(a);
    std::copy_n(a.data.data(), n, h_x);
}   