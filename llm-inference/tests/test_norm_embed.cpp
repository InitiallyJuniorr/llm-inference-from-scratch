#include "harness.h"
#include "ops.h"

static bool result(const char* name, double worst, int at, bool guard, double limit)
{
    const bool ok = worst <= limit && guard;
    std::printf("%-34s worst %8.3g at %-5d %s\n", name, worst, at, ok ? "ok" : "FAILED");
    if (!guard) std::printf("    wrote past the end of the output\n");
    return ok;
}

// The reference is computed in double precision. A result of 1 means: at the tolerance.
static bool test_layer_norm(const char* name, const std::vector<float>& h_x)
{
    const int D = static_cast<int>(h_x.size());
    const std::vector<float> h_w = test_values(D, 2), h_b = test_values(D, 3);
    float *d_x = to_device(h_x), *d_w = to_device(h_w), *d_b = to_device(h_b);
    float* d_y = to_device(std::vector<float>(D, guard_value));
    gpu::layer_norm(d_x, d_w, d_b, d_y, D);
    bool guard = false;
    const std::vector<float> h_got = from_device(d_y, D, guard);
    for (float* d : {d_x, d_w, d_b}) CUDA_CHECK(cudaFree(d));

    double mean = 0.0, variance = 0.0, worst = 0.0;
    for (float x : h_x) mean += double(x) / D;
    for (float x : h_x) variance += (x - mean) * (x - mean) / D;
    const double s = std::sqrt(variance + 1e-5);
    int at = -1;
    for (int i = 0; i < D && !std::isnan(worst); ++i) {
        const double z = (h_x[i] - mean) / s, y = z * h_w[i] + h_b[i];
        const double tolerance = 1e-5 * (1.0 + std::abs(mean) / s) *
                                 (std::abs(h_w[i]) * (1.0 + std::abs(z)) + std::abs(h_b[i]));
        const double diff = std::abs(h_got[i] - y);
        const double ratio = diff == 0.0 ? 0.0 : diff / tolerance;
        if (!(ratio <= worst)) { worst = ratio; at = i; }
    }
    return result(name, worst, at, guard, 1.0);
}

static bool test_embed(int token, int position)
{
    const int D = 768, V = 50257, context = 1024;
    static const std::vector<float> h_wte = test_values(V * D, 1);
    static const std::vector<float> h_wpe = test_values(context * D, 2);
    float *d_wte = to_device(h_wte), *d_wpe = to_device(h_wpe);
    float* d_y = to_device(std::vector<float>(D, guard_value));
    gpu::embed(token, position, d_wte, d_wpe, d_y, D);
    bool guard = false;
    const std::vector<float> h_got = from_device(d_y, D, guard);
    CUDA_CHECK(cudaFree(d_wte));
    CUDA_CHECK(cudaFree(d_wpe));
    double worst = 0.0;
    int at = -1;
    for (int i = 0; i < D && !std::isnan(worst); ++i) {
        const float y = h_wte[size_t(token) * D + i] + h_wpe[size_t(position) * D + i];
        const double diff = std::abs(double(h_got[i]) - y);
        if (!(diff <= worst)) { worst = diff; at = i; }
    }
    char name[64];
    std::snprintf(name, sizeof(name), "embed token %d at position %d", token, position);
    return result(name, worst, at, guard, 0.0);                  // one addition: exact
}

int main()
{
    std::vector<float> normal = test_values(768, 1), constant(768, 2.5f), tiny = normal,
                       shifted = normal, spike(768, 0.1f);
    for (float& x : tiny) x *= 0.003f;                           // here epsilon matters
    for (float& x : shifted) x += 200.0f;                        // cancellation
    spike[300] = 3000.0f;                                        // one dominating value
    bool ok = true;
    ok = test_layer_norm("layer_norm, ordinary row", normal) && ok;
    ok = test_layer_norm("layer_norm, constant row", constant) && ok;
    ok = test_layer_norm("layer_norm, tiny values", tiny) && ok;
    ok = test_layer_norm("layer_norm, large mean", shifted) && ok;
    ok = test_layer_norm("layer_norm, one large value", spike) && ok;
    for (const auto& [token, position] : {std::pair(0, 0), std::pair(50256, 0),
                                          std::pair(464, 5), std::pair(50256, 1023)})
        ok = test_embed(token, position) && ok;

    if (ok) {
        float *d_x = to_device(normal), *d_w = to_device(normal), *d_y = to_device(constant);
        std::printf("layer_norm %8.2f us\n",
                    us_per_call([&] { gpu::layer_norm(d_x, d_w, d_w, d_y, 768); }));
        std::printf("embed      %8.2f us\n",
                    us_per_call([&] { gpu::embed(0, 0, d_x, d_w, d_y, 768); }));
        for (float* d : {d_x, d_w, d_y}) CUDA_CHECK(cudaFree(d));
    }
    return ok ? 0 : 1;
}