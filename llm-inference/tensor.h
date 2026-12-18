#pragma once
#include <vector>
#include <unordered_map>
#include <string>

struct Tensor {
    std::vector<size_t> shape;
    std::vector<float> data; // flat
};

