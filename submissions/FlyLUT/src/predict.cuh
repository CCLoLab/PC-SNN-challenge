#pragma once

#include "encode.cuh"
#include "lut4.cuh"

namespace flylut {

// Unified single-warp free inference supporting any network up to 64 -> 32 -> 12.
__global__ void free_inference_kernel(
    const std::uint64_t* step_masks,
    const float* lut0, const float* b0,
    const float* lut1, const float* b1,
    int inputs, int hidden, int outputs,
    int* counts, int* predictions) {
    const int sample = blockIdx.x;
    const int j = threadIdx.x;

    const std::uint64_t my_in_mask = step_masks[sample * kSteps + j];
    float hidden_v = 0.0f;
    float output_v = 0.0f;
    int count = 0;

    for (int t = 0; t < kSteps; ++t) {
        const std::uint32_t low =
            __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(my_in_mask), t);
        const std::uint32_t high =
            (inputs > 32)
                ? __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(my_in_mask >> 32), t)
                : 0u;

        bool hidden_fired = false;
        if (j < hidden) {
            float charge = add_lut4(0.0f, low, lut0, kMaxHidden, j);
            if (inputs > 32) {
                charge = add_lut4(charge, high, lut0 + 8 * kLutEntries * kMaxHidden, kMaxHidden, j);
            }
            const auto st = if_step(hidden_v, charge + b0[j]);
            hidden_v = st.v_next;
            hidden_fired = st.spike;
        }
        const std::uint32_t active_hidden = __ballot_sync(0xffffffffu, hidden_fired);

        if (j < outputs) {
            const float charge = add_lut4(0.0f, active_hidden, lut1, kMaxOutputs, j) + b1[j];
            const auto st = if_step(output_v, charge);
            output_v = st.v_next;
            count += static_cast<int>(st.spike);
        }
    }

    if (counts != nullptr && j < outputs) {
        counts[sample * outputs + j] = count;
    }

    int best_class = 0;
    int best_count = __shfl_sync(0xffffffffu, count, 0);
    for (int k = 1; k < outputs; ++k) {
        const int c = __shfl_sync(0xffffffffu, count, k);
        if (c > best_count) {
            best_count = c;
            best_class = k;
        }
    }
    if (j == 0 && predictions != nullptr) {
        predictions[sample] = best_class;
    }
}

}  // namespace flylut
