#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

// Named copies of intermediate values, in the order in which they were computed.
struct Trace {
    std::vector<std::pair<std::string, std::vector<float>>> steps;
    void add(const std::string& name, const float* h_v, size_t n)
    {
        steps.emplace_back(name, std::vector<float>(h_v, h_v + n));
    }
};

// Compares two traces step by step. Stops at the first step that differs too much.
// The difference is measured against the largest value of the step.
inline bool compare(const Trace& ref, const Trace& got, double tolerance)
{
    if (ref.steps.size() != got.steps.size()) {
        std::printf("traces have %zu and %zu steps\n", ref.steps.size(), got.steps.size());
        return false;
    }
    for (size_t s = 0; s < ref.steps.size(); ++s) {
        const auto& [name, r] = ref.steps[s];
        const auto& [name_got, g] = got.steps[s];
        if (name != name_got || r.size() != g.size()) {
            std::printf("step %zu: %s (%zu values) against %s (%zu values)\n", s, name.c_str(),
                        r.size(), name_got.c_str(), g.size());
            return false;
        }
        double largest = 0.0, worst = 0.0;
        size_t at = 0;
        bool nan = false;
        for (size_t i = 0; i < r.size(); ++i) {
            const double diff = std::abs(double(r[i]) - double(g[i]));
            largest = std::max(largest, std::abs(double(r[i])));
            if (diff > worst) { worst = diff; at = i; }
            if (std::isnan(diff) && !nan) { nan = true; at = i; }
        }
        const double relative = largest > 0.0 ? worst / largest : worst;
        const bool ok = !nan && relative <= tolerance;
        std::printf("%-22s largest %9.3g   difference %8.1e  %s\n", name.c_str(), largest,
                    relative, ok ? "" : "<-- first difference");
        if (!ok) {
            std::printf("    element %zu: expected %.7g, got %.7g\n", at, r[at], g[at]);
            return false;
        }
    }
    return true;
}