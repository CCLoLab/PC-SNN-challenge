#pragma once

#include "neuron.cuh"

#include <cstdint>

namespace flylut {

// Simulate 32 input IF steps at runtime for arbitrary floating-point pixels.
// Packs both per-step masks (for forward/inference) and per-unit 32-bit spike masks (for sparse gradients).
__global__ void encode_inputs_kernel(const float* pixels, int n_samples, int inputs,
                                     std::uint64_t* step_masks, std::uint32_t* unit_masks) {
    const int s = blockIdx.x;
    if (s >= n_samples) return;
    const int j = threadIdx.x;

    const float q0 = (j < inputs) ? 0.5f * pixels[s * inputs + j] : 0.0f;
    const float q1 = (j + 32 < inputs) ? 0.5f * pixels[s * inputs + j + 32] : 0.0f;
    float v0 = 0.0f;
    float v1 = 0.0f;
    std::uint64_t my_step_mask = 0;
    std::uint32_t u0 = 0u;
    std::uint32_t u1 = 0u;

    for (int t = 0; t < kSteps; ++t) {
        bool sp0 = false;
        bool sp1 = false;
        if (j < inputs) {
            const auto st = if_step(v0, q0);
            v0 = st.v_next;
            sp0 = st.spike;
            if (sp0) u0 |= (1u << t);
        }
        if (j + 32 < inputs) {
            const auto st = if_step(v1, q1);
            v1 = st.v_next;
            sp1 = st.spike;
            if (sp1) u1 |= (1u << t);
        }
        const std::uint32_t low = __ballot_sync(0xffffffffu, sp0);
        const std::uint32_t high = __ballot_sync(0xffffffffu, sp1);
        const std::uint64_t combined = (static_cast<std::uint64_t>(high) << 32) | low;
        if (j == t) my_step_mask = combined;
    }

    step_masks[s * kSteps + j] = my_step_mask;
    if (unit_masks != nullptr) {
        if (j < inputs) unit_masks[s * kMaxInputs + j] = u0;
        if (j + 32 < inputs) unit_masks[s * kMaxInputs + 32 + j] = u1;
    }
}

}  // namespace flylut
