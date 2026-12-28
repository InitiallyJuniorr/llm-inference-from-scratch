#include "ops.h"
#include "cuda_check.h"
#include <stdexcept>

// Grid replaces: loop over els
// Each thread owns: el of v
// Loop inside: none
// Estimate (launch assumed 4 us):
//   n = 768:      9,216 bytes / 960 GB/s   = 0.01 us, math ~0.014 us  ->  ~4 us, limited by the launch
//   n = 786,432:  9.44 MB / 960 GB/s       = 9.8 us,  math ~0.5 us    ->  ~14 us, limited by memory
__global__ void kernel_add(float* d_x, const float* d_y, int n)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n)
    {
        d_x[i] += d_y[i];
    }
}

void gpu::add(float* d_x, const float* d_y, int n){
    if(n == 0) return;
    if(n <  0) throw std::runtime_error("kernel cannot add -n elements");

    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;
    kernel_add<<< num_blocks, block_size>>>(d_x, d_y, n);

    CUDA_CHECK(cudaGetLastError());
}

void gpu::gelu(float* d_x, int n)
{
}
