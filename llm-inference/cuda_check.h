#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Runs a CUDA call. If it reports an error, prints where and why, then exits.
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            std::fprintf(stderr, "%s:%d: %s\n  in: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err_), #call);       \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

