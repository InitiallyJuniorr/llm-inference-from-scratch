#include "ops.h"
#include "cuda_check.h"
#include <stdexcept>
#include <numbers>
#include <cmath>
#include <algorithm>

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
    if(n <  0) throw std::runtime_error("kernel cannot add negative size");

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
        d_x[i] = 0.5f * d_x[i] * (1.0f + std::tanh(sqrt_2_div_pi * (d_x[i] + 0.044715f * d_x[i] * d_x[i] * d_x[i])));
    }
}

void gpu::gelu(float* d_x, int n)
{
    if(n == 0) return;
    if(n < 0 ) throw std::runtime_error("kernel cannot perform gelu on negative size");

    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;

    kernel_gelu<<<num_blocks, block_size>>>(d_x, n);
    CUDA_CHECK(cudaGetLastError());
}

// Grid replaces:
// Thread owns:
// loop remains:
__global__ void kernel_linear(const float* d_x, const float* d_w, const float* d_b, float* d_y,
            int n_in, int n_out) 
{
    const int o = blockDim.x * blockIdx.x + threadIdx.x;
    if(o < n_out) {
        float total = d_b[o];

        for(int i = 0; i < n_in; ++i) {
            total += d_x[i] * d_w[n_out * i + o];
        } 
        d_y[o] = total;
    }
}

void gpu::linear(const float* d_x, const float* d_w, const float* d_b, float* d_y,
            int n_in, int n_out) 
{
    if(n_in == 0 || n_out == 0) return;
    if(n_in < 0  || n_out <  0) throw std::runtime_error("kernel cannot perform linear on negative size");

    const int block_size = 256;
    const int num_blocks = (n_out + block_size - 1) / block_size;

    kernel_linear<<<num_blocks, block_size>>>(d_x, d_w, d_b, d_y, n_in, n_out);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void kernel_logits(const float* d_x, const float* d_wte, float* d_y, int D, int V) 
{
    const int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v < V) {
        float total = 0.0f;
        for(int i = 0; i < D; ++i) {
            total += d_x[i] * d_wte[v * D + i];
        }
        d_y[v] = total;
    }
}

// D is n_embd
void gpu::logits(const float* d_x, const float* d_wte, float* d_y, int D, int V) 
{
    if(D == 0 || V == 0) return;
    if(D <  0 || V <  0) throw std::runtime_error("kernel cannot perform logits on negative size");

    const int block_size = 256;
    const int num_blocks = (V + block_size - 1) / block_size;

    kernel_logits<<<num_blocks, block_size>>>(d_x, d_wte, d_y, D, V);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void kernel_layer_norm(const float* d_x, const float* d_w, const float* d_b, float* d_y, int D)
{
    const     int i = blockDim.x * blockIdx.x + threadIdx.x;
    constexpr int norm_block =                          256;

    __shared__ float partial[norm_block];
    float sum = 0.0f;
    for(int j = 0; i + j < D; j += norm_block) sum += d_x[i + j];
    partial[i] = sum;
    __syncthreads();

    for(int j = norm_block / 2; j > 0; j /= 2) {
        if (i < j) partial[i] += partial[i + j];
        __syncthreads();
    }

    float mean = partial[0] / D;
    __syncthreads();
    sum = 0.0f;
    for(int j = 0; i + j < D; j+= norm_block) {
        float x = d_x[i + j];
        sum += (x - mean) * (x - mean);
    }

    partial[i] = sum;
    __syncthreads();

    for(int j = norm_block / 2; j > 0; j /= 2) {
        if (i < j) partial[i] += partial[i + j];
        __syncthreads();
    }

    float var = partial[0] / D;
    constexpr float tol = 1e-5f;
    for(int j = 0; i + j < D; j += norm_block) {
        d_y[i + j] = ((d_x[i + j] - mean) / (std::sqrt(var + tol))) * d_w[i + j] + d_b[i + j]; 
    }

}

void gpu::layer_norm(const float* d_x, const float* d_w, const float* d_b, float* d_y, int D)
{
    if(D == 0) return;
    if(D <  0) throw std::runtime_error("kernel cannot perform layer_norm on negative size");

    const int block_size = 256;
    const int num_blocks = 1;

    // grid size must be 1 as all threads must share the same mean (requires same block)
    kernel_layer_norm<<<num_blocks, block_size>>>(d_x, d_w, d_b, d_y, D);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void kernel_embed(int token, int pos, const float* d_wte, const float* d_wpe, float* d_y, int D) 
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    
    d_y[i] =  d_wte[token * D + i] + d_wpe[pos * D + i];
}


void gpu::embed(int token, int pos, const float* d_wte, const float* d_wpe, float* d_y, int D)
{
    if(D == 0) return;
    if(pos < 0 || token < 0 || D < 0) throw std::runtime_error("embed cannot take negative integer values");

    const int block_size = 256;
    const int num_blocks = (D + block_size - 1) / block_size;

    kernel_embed<<<num_blocks, block_size>>>(token, pos, d_wte, d_wpe, d_y, D);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void kernel_store_kv(const float* d_qkv, float* d_keys, float* d_vals, int pos, int D)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < D) {
        d_keys[pos * D + i] = d_qkv[    D + i];
        d_vals[pos * D + i] = d_qkv[2 * D + i];
    }
}

void gpu::store_kv(const float* d_qkv, float* d_keys, float* d_vals, int pos, int D) 
{
    if(D == 0) return;
    if(pos < 0 || D < 0) throw std::runtime_error("attn cannot take negative integer values");

    const int block_size = 256;
    const int num_blocks = (D + block_size - 1) / block_size;

    kernel_store_kv<<<num_blocks, block_size>>>(d_qkv, d_keys, d_vals, pos, D);
    CUDA_CHECK(cudaGetLastError());
}   

__global__ void kernel_scores(const float* d_qkv, const float* d_keys, float* d_scores, int n, int H, int D)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    const int h = i / n;
    const int t = i % n;

    if (i < H * n) {
        const int   head_dim   =                                           D / H;
        const float inv_sqrt_d =  1.0f / std::sqrt(static_cast<float>(head_dim));

        float score = 0.0f;
        for(int e = 0; e < head_dim; ++e) score += d_qkv[h * head_dim + e] * d_keys[t * D + h * head_dim + e];
        d_scores[i] = inv_sqrt_d * score;
    }
}

void gpu::scores(const float* d_qkv, const float* d_keys, float* d_scores, int n, int H, int D) 
{
    if(D == 0) return;
    if(H < 0 || D < 0 || n < 0) throw std::runtime_error("attn cannot take negative integer values");

    const int block_size = 256;
    const int num_blocks = (H * n + block_size - 1) / block_size;

    kernel_scores<<<num_blocks, block_size>>>(d_qkv, d_keys, d_scores, n, H, D);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void kernel_softmax(float* d_scores, int n, int H)
{
    const int i =                           threadIdx.x;
    const int h =                            blockIdx.x;
    constexpr int block =                           256;

    __shared__ float partial[block];
    float max_ = -INFINITY;

    // Fill out the max for partial
    for(int j = 0; i + j < n; j += block){
        max_ = fmaxf(max_, d_scores[h * n + i + j]);
    }
    partial[i] = max_;
    __syncthreads();

    // Reduce partial via max
    for(int j = (block / 2); j > 0; j /= 2){
        if(i < j) {
            partial[i] = fmaxf(partial[i], partial[i + j]);
        } 
        __syncthreads();
    }

    max_ = partial[0];
    __syncthreads();

    // Now partial = summed values of e^(s - m)
    float sum = 0.0f;
    for(int j = 0; i + j < n; j += block) sum += std::exp(d_scores[h * n + i + j] - max_);

    partial[i] = sum;
     __syncthreads();

    // reduces to partial[0] = sum(exp(s - m))
    for(int j = (block / 2); j > 0; j /= 2){
        if(i < j) {
            partial[i] += partial[i + j];
        } 
        __syncthreads();
    }

    float den = partial[0];
    for(int j = 0; i + j < n; j += block) d_scores[h * n + i + j] = std::exp(d_scores[h * n + i + j] - max_) / den; 
}

void gpu::softmax(float* d_scores, int n, int H)
{
    if(H < 0 || n < 0) throw std::runtime_error("attn cannot take negative integer values");

    const int block_size = 256;
    const int num_blocks = H;

    kernel_softmax<<<num_blocks, block_size>>>(d_scores, n, H);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void kernel_weighted_sum(const float* d_weights, const float* d_vals, float* d_y,
                  int n, int H, int D)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    const int head_dim = D / H;
    const int h = i / head_dim;

    if(i < D) {
        float sum = 0.0f;
        for(int t = 0; t < n; ++t) sum += d_weights[h * n + t] * d_vals[t * D + i];
        d_y[i] = sum;
    }
}


void gpu::weighted_sum(const float* d_weights, const float* d_vals, float* d_y,
                  int n, int H, int D)
{
    if(D == 0) return;
    if(H < 0 || D < 0 || n < 0) throw std::runtime_error("attn cannot take negative integer values");

    const int block_size = 256;
    const int num_blocks = (D + block_size - 1)/ block_size;

    kernel_weighted_sum<<<num_blocks, block_size>>>(d_weights, d_vals, d_y, n, H, D);
    CUDA_CHECK(cudaGetLastError());
}