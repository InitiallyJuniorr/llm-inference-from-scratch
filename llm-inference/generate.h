#pragma once
#include "tensor.h"
#include "forward.h"
#include "config.h"
#include <vector>
#include "string"


std::vector<int> generate(std::vector<int> tokens, const std::unordered_map<std::string, Tensor>& weights,
                        const Config& cfg, size_t max_new=1028, bool cached=true, bool gpu=false);
int parse_token(const std::string& s);
int argmax(const Tensor& tokens , std::size_t size, std::size_t vocab);