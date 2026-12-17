#include <iostream>
#include <iomanip>
#include "loader.h"
#include "config.h"
#include "forward.h"
#include "check.h"
#include <vector>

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
        
        const Config cfg;
        Tensor logits = forward(tokens, weights, cfg);
        check("logits", logits, get(ref, "logits"), 1e-2f);

        size_t T = tokens.size();
        size_t best = 0;
        for (size_t v = 1; v < cfg.vocab; v++) {
            if (logits.data[(T-1)*cfg.vocab + v] > logits.data[(T-1)*cfg.vocab + best])
                best = v;
        }
std::cout << "predicted token: " << best << "\n";
    } catch(const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    
    return 0;
}