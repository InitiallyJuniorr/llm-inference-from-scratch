#include <iostream>
#include "loader.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <file.safetensors>\n";
        return 1;
    }

    try {
        auto weights = load_safetensors(argv[1]);
        std::cout << "loaded " << weights.size() << " tensors\n";
    } catch(const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}