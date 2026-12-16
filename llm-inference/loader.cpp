#include "loader.h"
#include <fstream>
#include <format>
#include <stdexcept>
#include <iostream>
#include <cstdint>
#include <string>
#include <vector>
#include "json.hpp"

std::unordered_map<std::string, Tensor> load_safetensors(const std::string& path) {
    std::unordered_map<std::string, Tensor> tensors;
    std::ifstream f(path, std::ios::binary);

    if(!f) throw std::runtime_error("could not open " + path);

    uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
    if (!f) throw std::runtime_error("file too short to hold header length");

    std::cout << "header length: " << header_len << '\n';
    std::string header_str(header_len, '\0');

    f.read(header_str.data(), header_len);
    if (!f) throw std::runtime_error("could not read header");

    auto header = nlohmann::json::parse(header_str);
    // std::cerr << header.size() << " entries" << std::endl;

    for (auto& [name, info] : header.items()) {
        if (name == "__metadata__") continue; // First item
        auto dtype = info.at("dtype");
        auto shape = info.at("shape");
        if (dtype != "F32") continue;
        // std::cerr << name << " " << dtype;

        size_t els = 1;
        for (size_t d : shape) {
            els *= d;
            // std::cerr << " " << d; 
        }
        // std::cerr << std::endl;


        const auto& offsets = info.at("data_offsets");
        size_t begin = offsets.at(0).get<size_t>();
        size_t end = offsets.at(1).get<size_t>();
        size_t bytes = end - begin;
        
        if (bytes != els * sizeof(float)) throw std::runtime_error(std::format("tensor {} has a total byte discrepancy", name));    
        Tensor& t = tensors[name]; 

        size_t pos = 8 + header_len + begin;
        f.seekg(pos); // point file cursor towards start of elements

        t.shape = shape.get<std::vector<size_t>>();
        t.data.resize(els);
        f.read(reinterpret_cast<char*>(t.data.data()), end - begin);
        if (!f) throw std::runtime_error(std::format("could not read data for {}", name));
    }

    return tensors;
}

const Tensor& get(const std::unordered_map<std::string, Tensor>& m, const std::string& name) {
    auto it = m.find(name);
    if (it == m.end())
        throw std::runtime_error("missing tensor:" + name);
    return it->second;
}