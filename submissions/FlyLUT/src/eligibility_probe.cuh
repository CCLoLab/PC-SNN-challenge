#pragma once

#include "neuron.cuh"

#include <array>
#include <vector>

namespace flylut {

struct ProbeResult {
    std::array<int, 8> spikes{};
    std::array<float, 8> voltage{};
    std::array<float, 24> eligibility{};
    std::array<float, 6> gradient_sum{};
};

// Host-side forward recurrence for the official four-step eligibility probe.
inline ProbeResult eligibility_probe(const std::vector<double>& charge,
                                     const std::vector<double>& pre,
                                     const std::vector<double>& error) {
    ProbeResult result;
    std::array<float, 2> voltage{};
    std::array<float, 6> p{}, trace{};
    for (int t = 0; t < 4; ++t) {
        for (int j = 0; j < 2; ++j) {
            const int index = t * 2 + j;
            const auto state = if_step(voltage[j], static_cast<float>(charge[index]));
            voltage[j] = state.v_next;
            result.voltage[index] = state.v_next;
            result.spikes[index] = state.spike;
            const float g = surrogate_slope(state.u);
            for (int i = 0; i < 3; ++i) {
                const int synapse = i * 2 + j;
                const float input = i == 2 ? 1.0f : static_cast<float>(pre[t * 2 + i]);
                const float d = p[synapse] + input;
                const float k = g * d;
                p[synapse] = d - k;
                trace[synapse] += trace_alpha * (k - trace[synapse]);
                result.eligibility[t * 6 + synapse] = trace[synapse];
                result.gradient_sum[synapse] -= static_cast<float>(error[index]) * trace[synapse];
            }
        }
    }
    return result;
}

}  // namespace flylut
