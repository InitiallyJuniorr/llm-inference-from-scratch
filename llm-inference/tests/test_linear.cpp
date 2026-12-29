#include "harness.h"
#include "ops.h"
#include <algorithm>

// Compares sums of products with a double-precision reference. The error is counted in
// units of the rounding of the terms (Equation 18.4).
struct Sums {
    std::vector<double> sum, size;
    explicit Sums(int n) : sum(n, 0.0), size(n, 0.0) {}
    void add(int j, double term) { sum[j] += term; size[j] += std::abs(term); }
    bool check(const char* name, const std::vector<float>& h_got, bool guard) const
    {
        double worst = 0.0;
        int at = -1;
        for (int j = 0; j < int(sum.size()) && !std::isnan(worst); ++j) {
            const double units = std::abs(h_got[j] - sum[j]) / (size[j] * 0x1p-24);
            if (!(units <= worst)) { worst = units; at = j; }        // NaN counts as worse
        }
        const bool ok = worst <= 32.0 && guard;
        std::printf("%-24s worst error %8.3g units at %-6d %s\n", name, worst, at,
                    ok ? "ok" : "FAILED");
        if (!guard) std::printf("    wrote past the end of the output\n");
        return ok;
    }
};

static bool test_linear(int n_in, int n_out)
{
    const std::vector<float> h_x = test_values(n_in, 1);
    const std::vector<float> h_w = test_values(n_in * n_out, 2);
    const std::vector<float> h_b = test_values(n_out, 3);
    float *d_x = to_device(h_x), *d_w = to_device(h_w), *d_b = to_device(h_b);
    float* d_y = to_device(std::vector<float>(n_out, guard_value));
    gpu::linear(d_x, d_w, d_b, d_y, n_in, n_out);

    bool guard = false, unused = false;
    const std::vector<float> h_got = from_device(d_y, n_out, guard);
    const bool same = from_device(d_x, n_in, unused) == h_x &&
                      from_device(d_w, n_in * n_out, unused) == h_w &&
                      from_device(d_b, n_out, unused) == h_b;
    Sums ref(n_out);
    for (int j = 0; j < n_out; ++j) ref.add(j, h_b[j]);
    for (int i = 0; i < n_in; ++i)
        for (int j = 0; j < n_out; ++j) ref.add(j, double(h_x[i]) * h_w[size_t(i) * n_out + j]);
    char name[48];
    std::snprintf(name, sizeof(name), "linear %d -> %d", n_in, n_out);
    if (!same) std::printf("    linear changed one of its inputs\n");
    return ref.check(name, h_got, guard) && same;
}

static bool test_logits(int D, int V)
{
    const std::vector<float> h_x = test_values(D, 4), h_wte = test_values(V * D, 5);
    float *d_x = to_device(h_x), *d_wte = to_device(h_wte);
    float* d_y = to_device(std::vector<float>(V, guard_value));
    gpu::logits(d_x, d_wte, d_y, D, V);
    bool guard = false;
    const std::vector<float> h_got = from_device(d_y, V, guard);
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_wte));
    Sums ref(V);
    for (int v = 0; v < V; ++v)
        for (int i = 0; i < D; ++i) ref.add(v, double(h_x[i]) * h_wte[size_t(v) * D + i]);
    char name[48];
    std::snprintf(name, sizeof(name), "logits %d -> %d", D, V);
    return ref.check(name, h_got, guard);
}

// Times f(weights) on 256 MB of different weights in turn, so that none is found in L2.
template <class F>
static void time_it(const char* name, size_t count, F f)
{
    const int copies = std::max(1, int((size_t(256) << 20) / (count * sizeof(float))));
    float* d_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, copies * count * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_w, 0, copies * count * sizeof(float)));
    int next = 0;
    const double us = us_per_call([&] { f(d_w + (next++ % copies) * count); }, 300);
    std::printf("%-24s %8.2f us  %6.0f GB/s   limit %6.1f us\n", name, us,
                count * 4 / us / 1000.0, count * 4 / 960e3);
    CUDA_CHECK(cudaFree(d_w));
}

int main()
{
    // Odd shapes first: they find index mistakes that square ones hide.
    const int shapes[][2] = {{1, 1},     {5, 7},     {33, 257},   {100, 1000},
                             {768, 768}, {768, 2304}, {768, 3072}, {3072, 768}};
    bool linear_ok = true, logits_ok = true;
    for (const auto& [n_in, n_out] : shapes) linear_ok = test_linear(n_in, n_out) && linear_ok;
    for (const auto& [D, V] : {std::pair(5, 7), std::pair(33, 257), std::pair(768, 50257)})
        logits_ok = test_logits(D, V) && logits_ok;

    float* d_x = to_device(std::vector<float>(3072, 1.0f));
    float* d_b = to_device(std::vector<float>(3072, 1.0f));
    float* d_y = to_device(std::vector<float>(50257, 0.0f));
    if (linear_ok)
        for (const auto& [n_in, n_out] : {std::pair(768, 2304), std::pair(768, 768),
                                          std::pair(768, 3072), std::pair(3072, 768)}) {
            char name[48];
            std::snprintf(name, sizeof(name), "linear %d -> %d", n_in, n_out);
            time_it(name, size_t(n_in) * n_out, [&, n_in = n_in, n_out = n_out](const float* d_w) {
                gpu::linear(d_x, d_w, d_b, d_y, n_in, n_out);
            });
        }
    if (logits_ok)
        time_it("logits 768 -> 50257", size_t(768) * 50257,
                [&](const float* d_wte) { gpu::logits(d_x, d_wte, d_y, 768, 50257); });
    for (float* d : {d_x, d_b, d_y}) CUDA_CHECK(cudaFree(d));
    return linear_ok && logits_ok ? 0 : 1;
}