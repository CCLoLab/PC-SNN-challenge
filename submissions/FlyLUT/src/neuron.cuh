#pragma once

#include <cmath>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define FLYLUT_HD __host__ __device__
#else
#define FLYLUT_HD
#endif

namespace flylut {

inline constexpr int forward_steps = 32;
inline constexpr int kSteps = forward_steps;
inline constexpr int kMaxInputs = 64;
inline constexpr int kMaxHidden = 32;
inline constexpr int kMaxOutputs = 12;
inline constexpr float trace_alpha = 0.3934693402873666f;  // 1 - exp(-0.5)

struct IFStep {
    float u;
    bool spike;
    float v_next;
};

FLYLUT_HD inline IFStep if_step(float voltage, float charge) {
    const float u = voltage + charge;
    const bool spike = u >= 1.0f;
    return {u, spike, u - static_cast<float>(spike)};
}

FLYLUT_HD inline float surrogate_slope(float u) {
    const float diff = u - 1.0f;
    const float abs_diff = diff < 0.0f ? -diff : diff;
    const float denominator = 1.0f + 2.0f * abs_diff;
    return 0.5f / (denominator * denominator);
}

}  // namespace flylut
