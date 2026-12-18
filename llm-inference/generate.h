#pragma once
#include "tensor.h"
#include "forward.h"
#include "config.h"
#include <vector>
#include "string"


std::vector<int> generate(const std::vector<std::string>& s_tokens, const std::unordered_map<std::string, Tensor>& weights,
                        const Config& cfg);
