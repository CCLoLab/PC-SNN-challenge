#pragma once

#include "neuron.cuh"

#include <cstdint>

namespace flylut {

inline constexpr int kLutBits = 4;
inline constexpr int kLutEntries = 1 << kLutBits;  // 16
inline constexpr int kMaxGroups0 = (kMaxInputs + kLutBits - 1) / kLutBits;  // 16
inline constexpr int kMaxGroups1 = (kMaxHidden + kLutBits - 1) / kLutBits;  // 8

// Build one 4-input group's 16 subset-sum entries in registers and write coalesced.
__device__ inline void build_weight_lut_group(
    const float* w0, const float* w1,
    int inputs, int hidden, int outputs,
    float* lut0, float* lut1) {
    const int groups_0 = (inputs + kLutBits - 1) / kLutBits;
    const int groups_1 = (hidden + kLutBits - 1) / kLutBits;
    const int total_groups = groups_0 + groups_1;
    const int blk = static_cast<int>(blockIdx.x);
    if (blk >= total_groups) return;

    const bool is_layer0 = (blk < groups_0);
    const int g = is_layer0 ? blk : (blk - groups_0);
    const int pre = is_layer0 ? inputs : hidden;
    const int post = is_layer0 ? hidden : outputs;
    const int post_stride = is_layer0 ? kMaxHidden : kMaxOutputs;
    const float* weights = is_layer0 ? w0 : w1;
    float* table = (is_layer0 ? lut0 : lut1) + g * kLutEntries * post_stride;

    const int j = threadIdx.x;
    if (j >= post) return;

    const int i0 = g * kLutBits;
    const float r0 = (i0 + 0 < pre) ? weights[(i0 + 0) * post + j] : 0.0f;
    const float r1 = (i0 + 1 < pre) ? weights[(i0 + 1) * post + j] : 0.0f;
    const float r2 = (i0 + 2 < pre) ? weights[(i0 + 2) * post + j] : 0.0f;
    const float r3 = (i0 + 3 < pre) ? weights[(i0 + 3) * post + j] : 0.0f;

    const float r01 = r0 + r1;
    const float r02 = r0 + r2;
    const float r12 = r1 + r2;
    const float r012 = r01 + r2;

    table[0 * post_stride + j] = 0.0f;
    table[1 * post_stride + j] = r0;
    table[2 * post_stride + j] = r1;
    table[3 * post_stride + j] = r01;
    table[4 * post_stride + j] = r2;
    table[5 * post_stride + j] = r02;
    table[6 * post_stride + j] = r12;
    table[7 * post_stride + j] = r012;
    table[8 * post_stride + j] = r3;
    table[9 * post_stride + j] = r0 + r3;
    table[10 * post_stride + j] = r1 + r3;
    table[11 * post_stride + j] = r01 + r3;
    table[12 * post_stride + j] = r2 + r3;
    table[13 * post_stride + j] = r02 + r3;
    table[14 * post_stride + j] = r12 + r3;
    table[15 * post_stride + j] = r012 + r3;
}

// Warp-uniform sparse nibble scan across active 4-bit groups.
__device__ inline float add_lut4(float sum, std::uint32_t mask,
                                 const float* table, int post_stride, int j) {
    while (mask) {
        const int g = (__ffs(mask) - 1) >> 2;
        const std::uint32_t nibble = (mask >> (g * 4)) & 0xfu;
        sum += table[(g * kLutEntries + static_cast<int>(nibble)) * post_stride + j];
        mask &= ~(0xfu << (g * 4));
    }
    return sum;
}

}  // namespace flylut
