#include "harness.h"
#include "ops.h"

static bool test_add(int n)
{
    const std::vector<float> h_x = test_values(n, 1), h_y = test_values(n, 2);
    std::vector<float> h_ref = h_x;
    cpu::add(h_ref.data(), h_y.data(), n);

    float* d_x = to_device(h_x);
    float* d_y = to_device(h_y);
    gpu::add(d_x, d_y, n);

    bool x_guard = false, y_guard = false;
    const std::vector<float> h_got = from_device(d_x, n, x_guard);
    const std::vector<float> h_y_after = from_device(d_y, n, y_guard);
    bool ok = check("add", h_ref, h_got, x_guard, 0.0);          // must match exactly
    if (h_y_after != h_y || !y_guard) {
        std::printf("    add changed its input y\n");
        ok = false;
    }
    return ok;
}

static bool test_gelu(int n)
{
    const std::vector<float> h_x = test_values(n, 3);
    std::vector<float> h_ref = h_x;
    cpu::gelu(h_ref.data(), n);

    float* d_x = to_device(h_x);
    gpu::gelu(d_x, n);

    bool guard = false;
    const std::vector<float> h_got = from_device(d_x, n, guard);
    return check("gelu", h_ref, h_got, guard, 2e-6);             // derived in 18.3
}

int main()
{
    const int sizes[] = {1, 31, 32, 33, 255, 256, 257, 768, 3072, 100000};
    bool add_ok = true, gelu_ok = true;
    for (int n : sizes) add_ok = test_add(n) && add_ok;
    for (int n : sizes) gelu_ok = test_gelu(n) && gelu_ok;

    // Time each operation once it is correct. 1024 rows is a full context.
    const int rows = 1024;
    float* d_x = to_device(std::vector<float>(rows * 3072, 0.0f));
    float* d_y = to_device(std::vector<float>(rows * 768, 0.0f));
    if (add_ok) {
        std::printf("add   1 row      %8.2f us\n", us_per_call([&] { gpu::add(d_x, d_y, 768); }));
        std::printf("add   1024 rows  %8.2f us\n",
                    us_per_call([&] { gpu::add(d_x, d_y, rows * 768); }));
    }
    if (gelu_ok) {
        std::printf("gelu  1 row      %8.2f us\n", us_per_call([&] { gpu::gelu(d_x, 3072); }));
        std::printf("gelu  1024 rows  %8.2f us\n",
                    us_per_call([&] { gpu::gelu(d_x, rows * 3072); }));
    }
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    return add_ok && gelu_ok ? 0 : 1;
}