#pragma once
#include "tensor.h"


Tensor embed(const std::vector<int>& ids, const Tensor& wte, const Tensor& wpe, const Config& cfg);