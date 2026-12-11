#pragma once
#include <string>
#include <unordered_map>
#include "tensor.h"
#include <iostream>

std::unordered_map<std::string, Tensor> load_safetensors(const std::string& path);