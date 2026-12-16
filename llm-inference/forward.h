#pragma once
#include "tensor.h"
#include "config.h"

Tensor embed(const std::vector<int>& ids, const Tensor& wte, const Tensor& wpe, const Config& cfg);