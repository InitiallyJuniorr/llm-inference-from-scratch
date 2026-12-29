#include "harness.h"
#include "ops.h"
#include <algorithm>

constexpr int H = 12, D = 768, E = D / H, CONTEXT = 1024;

static bool line(const char* step, int n, double worst, double limit, bool guard)
{
    const bool ok = worst <= limit && guard;                     // NaN fails
    std::printf("%-13s n=%-5d worst %8.2g  limit %7.1g  %s\n", step, n, worst, limit,
                ok ? "ok" : "FAILED");
    if (!guard) std::printf("    wrote past the end of the output\n");
    return ok;
}

// Keeps the largest value, and keeps NaN once it has appeared.
static void track(double& worst, double value)
{
    if (!std::isnan(worst) && !(value <= worst)) worst = value;
}

// Runs the four steps for the token at position n - 1. Every step gets a correct input
// from the reference, so that a mistake shows up in the step that made it.
static bool test_attention(int n)
{
    std::vector<float> h_qkv = test_values(3 * D, 1);
    std::vector<float> h_keys = test_values(CONTEXT * D, 2), h_values = test_values(CONTEXT * D, 3);
    for (float& q : h_qkv) q = std::clamp(q, -4.0f, 4.0f);
    for (int e = 0; e < E; ++e) h_qkv[7 * E + e] *= 30.0f;       // head 7: very large scores
    bool guard = false, ok = true;

    // 1. store_kv
    float *d_qkv = to_device(h_qkv), *d_keys = to_device(h_keys), *d_values = to_device(h_values);
    gpu::store_kv(d_qkv, d_keys, d_values, n - 1, D);
    std::copy_n(&h_qkv[D], D, &h_keys[size_t(n - 1) * D]);
    std::copy_n(&h_qkv[2 * D], D, &h_values[size_t(n - 1) * D]);
    bool values_guard = false;
    const bool stored = from_device(d_keys, CONTEXT * D, guard) == h_keys &&
                        from_device(d_values, CONTEXT * D, values_guard) == h_values;
    ok = line("store_kv", n, stored ? 0.0 : 1.0, 0.0, guard && values_guard) && ok;
    d_keys = to_device(h_keys);
    d_values = to_device(h_values);

    // 2. scores: q . k / 8, in rounding units as in Equation 18.4
    std::vector<float> h_scores(H * n);
    float* d_scores = to_device(std::vector<float>(H * n, guard_value));
    gpu::scores(d_qkv, d_keys, d_scores, n, H, D);
    std::vector<float> h_got = from_device(d_scores, H * n, guard);
    double worst = 0.0;
    for (int h = 0; h < H; ++h)
        for (int t = 0; t < n; ++t) {
            double sum = 0.0, size = 0.0;
            for (int e = 0; e < E; ++e) {
                const double term = double(h_qkv[h * E + e]) * h_keys[size_t(t) * D + h * E + e];
                sum += term;
                size += std::abs(term);
            }
            h_scores[h * n + t] = float(sum / 8.0);
            track(worst, std::abs(h_got[h * n + t] - sum / 8.0) / (size / 8.0 * 0x1p-24));
        }
    ok = line("scores", n, worst, 32.0, guard) && ok;

    // 3. softmax, each head by itself
    std::vector<double> weights(H * n);
    std::vector<float> h_weights(H * n);
    for (int h = 0; h < H; ++h) {
        const double largest = *std::max_element(&h_scores[h * n], &h_scores[h * n] + n);
        double sum = 0.0;
        for (int t = 0; t < n; ++t) sum += std::exp(h_scores[h * n + t] - largest);
        for (int t = 0; t < n; ++t) {
            weights[h * n + t] = std::exp(h_scores[h * n + t] - largest) / sum;
            h_weights[h * n + t] = float(weights[h * n + t]);
        }
    }
    d_scores = to_device(h_scores);
    gpu::softmax(d_scores, n, H);
    h_got = from_device(d_scores, H * n, guard);
    worst = 0.0;
    for (int k = 0; k < H * n; ++k) track(worst, std::abs(h_got[k] - weights[k]));
    ok = line("softmax", n, worst, 2e-6, guard) && ok;

    // 4. weighted sum of the values
    float* d_weights = to_device(h_weights);
    float* d_y = to_device(std::vector<float>(D, guard_value));
    gpu::weighted_sum(d_weights, d_values, d_y, n, H, D);
    h_got = from_device(d_y, D, guard);
    worst = 0.0;
    for (int k = 0; k < D; ++k) {
        double sum = 0.0, size = 0.0;
        for (int t = 0; t < n; ++t) {
            const double term = double(h_weights[k / E * n + t]) * h_values[size_t(t) * D + k];
            sum += term;
            size += std::abs(term);
        }
        track(worst, std::abs(h_got[k] - sum) / (size * 0x1p-24));
    }
    ok = line("weighted_sum", n, worst, 64.0, guard) && ok;

    if (ok && (n == 107 || n == CONTEXT)) {
        d_scores = to_device(h_scores);
        d_y = to_device(std::vector<float>(D, 0.0f));
        std::printf("    n=%d: scores %.2f us, softmax %.2f us, weighted_sum %.2f us\n", n,
                    us_per_call([&] { gpu::scores(d_qkv, d_keys, d_scores, n, H, D); }),
                    us_per_call([&] { gpu::softmax(d_scores, n, H); }),
                    us_per_call([&] { gpu::weighted_sum(d_weights, d_values, d_y, n, H, D); }));
        CUDA_CHECK(cudaFree(d_scores));
        CUDA_CHECK(cudaFree(d_y));
    }
    for (float* d : {d_qkv, d_keys, d_values, d_weights}) CUDA_CHECK(cudaFree(d));
    return ok;
}

int main()
{
    bool ok = true;
    for (int n : {1, 2, 7, 107, CONTEXT}) ok = test_attention(n) && ok;
    return ok ? 0 : 1;
}