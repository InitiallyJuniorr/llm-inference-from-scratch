#include <iostream>
#include <iomanip>
#include "loader.h"
#include "config.h"
#include "forward.h"
#include "check.h"
#include <vector>

void block_0() {
    
    return;
}

// Hardcoded tokens for test prompt "test 1 2 3"
std::vector<int> tokens = {9288, 352, 362, 513};


int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <file.safetensors>\n";
        return 1;
    }

    try {
        auto weights = load_safetensors(argv[1]);
        auto ref = load_safetensors(argv[2]);
        std::cout << "loaded " << weights.size() << " tensors\n";
        const Tensor& wte = weights.at("wte.weight");
        const Tensor& wpe = weights.at("wpe.weight");

        Config cfg;
        Tensor x = embed(tokens, wte, wpe, cfg);
        check("embed", x, ref.at("transformer.drop"), 1e-5f);

    } catch(const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    

}