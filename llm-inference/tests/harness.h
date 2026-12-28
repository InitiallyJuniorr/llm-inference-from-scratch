#pragma once
#include "cuda_check.h"
#include <chrono>
#include <cmath>
#include <random>
#include <vector>

// ---- Test values: a few special ones first, then random ones ----
inline std::vector<float> test_values(int n, unsigned seed)
{
    const float special[] = {0.0f, 1.0f, -1.0f, 0.5f, -0.75f, 3.0f, -3.0f, 10.0f, -10.0f, 1e-20f};
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    std::vector<float> h_v(n);
    for (int i = 0; i < n; ++i) h_v[i] = i < 10 ? special[(i + seed) % 10] : normal(rng);
    return h_v;
}

// ---- Device arrays with a guard zone behind them ----
constexpr int guard_size = 1024;
constexpr float guard_value = -12345.0f;

inline float* to_device(const std::vector<float>& h_v)
{
    std::vector<float> h_all(h_v);
    h_all.resize(h_v.size() + guard_size, guard_value);
    float* d_v = nullptr;
    CUDA_CHECK(cudaMalloc(&d_v, h_all.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_v, h_all.data(), h_all.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    return d_v;
}

// Copies the first n values back, checks the guard zone, and frees the array.
inline std::vector<float> from_device(float* d_v, int n, bool& guard_ok)
{
    std::vector<float> h_all(n + guard_size);
    CUDA_CHECK(cudaMemcpy(h_all.data(), d_v, h_all.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_v));
    guard_ok = true;
    for (int i = n; i < n + guard_size; ++i) guard_ok = guard_ok && h_all[i] == guard_value;
    h_all.resize(n);
    return h_all;
}

// ---- Compare, and report the first element that is wrong ----
inline bool check(const char* name, const std::vector<float>& h_ref,
                  const std::vector<float>& h_got, bool guard_ok, double tolerance)
{
    const int n = static_cast<int>(h_ref.size());
    double max_diff = 0.0;
    int bad = 0, first = -1;
    for (int i = 0; i < n; ++i) {
        const double diff = std::abs(double(h_ref[i]) - double(h_got[i]));
        if (diff > max_diff) max_diff = diff;
        if (!(diff <= tolerance)) {                  // written this way so that NaN counts
            if (first < 0) first = i;
            ++bad;
        }
    }
    const bool ok = bad == 0 && guard_ok;
    std::printf("%-16s n=%-7d max diff %-11.3g %s\n", name, n, max_diff, ok ? "ok" : "FAILED");
    if (bad > 0)
        std::printf("    %d wrong, first at %d: expected %.9g, got %.9g\n", bad, first,
                    h_ref[first], h_got[first]);
    if (!guard_ok) std::printf("    wrote past the end of the array\n");
    return ok;
}

// ---- Average microseconds per call, with calls queued back to back ----
template <class F>
double us_per_call(F f, int repeats = 1000)
{
    for (int r = 0; r < 20; ++r) f();                // warm-up
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeats; ++r) f();
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::chrono::duration<double, std::micro> us =
        std::chrono::steady_clock::now() - start;
    return us.count() / repeats;
}