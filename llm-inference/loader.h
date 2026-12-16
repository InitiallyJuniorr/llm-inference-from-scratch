#pragma once
#include <string>
#include <unordered_map>
#include "tensor.h"
#include <iostream>

std::unordered_map<std::string, Tensor> load_safetensors(const std::string& path);
const Tensor& get(const std::unordered_map<std::string, Tensor>& m, const std::string& name);