#include "check.h"
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <format>
#include <iostream>

float max_abs_diff(const Tensor& a, const Tensor& b, const std::string& name) {
    if (a.data.size() != b.data.size()  ) {
        throw std::runtime_error(std::format
            ("{}: cannot compare uneven tensors, size {} vs {}", name, a.data.size(), b.data.size()));
    }

    float worst = 0.0f;
    for(size_t i = 0; i < a.data.size(); i++) {
        float comp = std::fabs(a.data[i] - b.data[i]);
        if (std::isnan(comp)) {
            throw std::runtime_error(std::format("{}: NaN elements at {}", name, i));
        }

        worst = std::max(worst, comp);
    }

    return worst;
}


float check(const std::string& name, const Tensor& mine, const Tensor& ref, float tol) {
    float d = max_abs_diff(mine, ref, name);
    std:: cerr << name << ": max diff " << d << std::endl;
    if (d > tol) {
        throw std::runtime_error(std::format("{} exceeds tolerenace", name));
    }

    return d;
}
