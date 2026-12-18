#include <iostream>
#include <iomanip>
#include "loader.h"
#include "config.h"
#include "forward.h"
#include "check.h"
#include "generate.h"
#include <vector>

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
        std::cout << "loaded " << weights.size() << " tensors\n";
        
        const Config cfg;
        std::vector<std::string> s_tokens(argc - 3);

        for(int i = 3; i < argc; i++) {
            s_tokens[i - 3] = argv[i];
        }

        std::vector<int> out = generate(s_tokens, weights, cfg);
        for (size_t i = 0; i < out.size(); i++) std:: cout << out[i] << std::endl;

    } catch(const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    
    return 0;
}