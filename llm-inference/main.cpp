#include <iostream>
#include <iomanip>
#include "loader.h"
#include "config.h"
#include "forward.h"
#include "check.h"
#include "generate.h"
#include <vector>
#include <cassert>

// Hardcoded tokens for test prompt "test 1 2 3"
std::vector<int> tokens = {9288, 352, 362, 513};


int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Too few inputs\n";
        return 1;
    }

    try {
        auto weights = load_safetensors(argv[1]);
        auto ref = load_safetensors(argv[2]);
        // std::cout << "loaded " << weights.size() << " tensors\n";
        
        const Config cfg;
        size_t max_new = 1024;
        bool gpu = false;
        std::vector<int> tokens;

        for(int i = 3; i < argc; i++) {
            if (std::string(argv[i]) == "--max-new") {
                if (i + 1 >= argc) throw std::runtime_error("flag must be followed by a value");
                max_new = static_cast<std::size_t>(std::stoi(argv[i+1]));
                i += 1;
                continue;
            }
            if (std::string(argv[i]) == "--gpu") { gpu = true; continue; }
            tokens.push_back(parse_token(argv[i]));
        }


        // const Tensor& wte = get(weights, "wte.weight"); 
        // const Tensor& wpe = get(weights, "wpe.weight");

        std::vector<int> out;
        // std::cerr << "NOT CACHED: \n";
        // std::vector<int> out = generate(tokens, weights, cfg, max_new, false);
        // for (size_t i = 0; i < out.size(); i++) std:: cout << out[i] << std::endl;

        // std::cerr << "CACHED: \n";
        out = generate(tokens, weights, cfg, max_new, true, gpu);
        for (size_t i = 0; i < out.size(); i++) std:: cout << out[i] << std::endl;
        std::cerr << "avg ms per logits: " << logits_mseconds / logits_calls << std::endl;

    } catch(const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    
    return 0;
}