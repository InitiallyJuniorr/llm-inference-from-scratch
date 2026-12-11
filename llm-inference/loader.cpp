#include "loader.h"
#include <fstream>
#include <format>
#include <stdexcept>
#include "json.hpp"
#include "loader.h"

std::unordered_map<std::string, Tensor> load_safetensors(const std::string& path) {
    std::unordered_map<std::string, Tensor> tensors;
    std::ifstream f(path, std::ios::binary);

    if(!f) throw std::runtime_error("could not open " + path);

    uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
    if (!f) throw std::runtime_error("file too short to hold header length");

    std::cout << "header length: " << header_len << "\n";

    return tensors;
}