#include "forward_gpu.h"
#include "loader.h"

int main(int argc, char** argv)
{
    if (argc < 2) return 1;
    Config cfg;
    auto weights = load_safetensors(argv[1]);
    GpuEngine g;
    gpu_setup(g, weights, cfg);
    gpu_free(g);
}