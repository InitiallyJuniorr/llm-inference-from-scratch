#pragma once
#include <string>
#include "tensor.h"

float max_abs_diff(const Tensor& a, const Tensor&b, const std::string& name);
float check(const std::string& name, const Tensor& mine, const Tensor& ref, float tol);

