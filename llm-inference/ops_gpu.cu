#include "ops.h"
#include "cuda_check.h"
#include <stdexcept>
#include <numbers>
#include <cmath>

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

// Grid replaces: loop over els
// Each thread: owns el of v
// Loop inside: 
// Estimate (launch assumed 4 us):
//  n = 3072:      t_launch + max(0.03us, ~0.029 us) -> ~7us,  limited by launch
//  n = 3,145,728: t_launch + max(26us, 4us)         -> ~33us, limited by memory (assuming launche ~6.8 based on prev tests)     

__global__ void kernel_gelu(float* d_x, int n)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    const float sqrt_2_div_pi = std::sqrt(2 / std::numbers::pi_v<float>);
    if (i < n) 
    {
        d_x[i] = 0.5 * d_x[i] * (1 + std::tanh(sqrt_2_div_pi * (d_x[i] + 0.044715f * d_x[i] * d_x[i] * d_x[i])));
    }
}

void gpu::gelu(float* d_x, int n)
{
    if(n == 0) return;
    if(n < 0 ) throw std::runtime_error("kernel cannot perform gelu on -n elements");

    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;
    kernel_gelu<<<num_blocks, block_size>>>(d_x, n);

    CUDA_CHECK(cudaGetLastError());
}
