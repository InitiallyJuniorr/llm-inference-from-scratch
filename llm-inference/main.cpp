#include <iostream>
#include <iomanip>
#include "loader.h"
#include <cmath>

void block_0() {
    
    return;
}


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
        std::cout << std::setprecision(8) << wte.data[0] << " " << wte.data[1] << " " << wte.data[2] << "\n";
        } catch(const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    

}