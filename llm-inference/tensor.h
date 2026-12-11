#pragma once
#include <vector>

struct Tensor {
    std::vector<size_t> shape;
    std::vector<float> data; // flat
};