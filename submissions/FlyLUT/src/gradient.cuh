#pragma once

#include "forward.cuh"

namespace flylut {

// One block owns one presynaptic row (or bias row) across all postsynaptic units.
// Eight warps stride across samples in the batch and visit only active firing steps via __ffs.
__global__ void __launch_bounds__(kGradWarps * 32)
gradient_sgd_kernel(
    TrainParams p, int start, int n, const int* batch_order, const int* epoch_offset_ptr) {
    __shared__ float sh_red[kGradWarps][kMaxHidden];

    const int j = threadIdx.x;
    const int w = threadIdx.y;

    if (p.compute_energy && blockIdx.x == 0 && w == 0 && j == 0) {
        float total = 0.0f;
        for (int s = 0; s < n; ++s) total += p.sample_energy[s];
        *p.mean_energy = total / static_cast<float>(n * kSteps);
    }

    const int rows_0 = p.inputs + 1;
    const bool is_layer0 = (static_cast<int>(blockIdx.x) < rows_0);
    const int i = is_layer0 ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) - rows_0);
    const int pre = is_layer0 ? p.inputs : p.hidden;
    const int post = is_layer0 ? p.hidden : p.outputs;
    if (i > pre) return;

    const int r_stride = is_layer0 ? kMaxHidden : kMaxOutputs;
    const float* r_buf = is_layer0 ? p.r_hidden : p.r_output;
    float* weights = is_layer0 ? p.w0 : p.w1;
    float* bias = is_layer0 ? p.b0 : p.b1;

    const int* order =
        batch_order ? (epoch_offset_ptr ? batch_order + *epoch_offset_ptr : batch_order) : nullptr;

    float acc = 0.0f;
    for (int s = w; s < n; s += kGradWarps) {
        std::uint32_t mask32;
        if (i == pre) {
            mask32 = 0xffffffffu;
        } else if (is_layer0) {
            const int source = order ? order[s] : (start + s);
            mask32 = p.train_unit_masks[source * kMaxInputs + i];
        } else {
            mask32 = p.batch_h_unit_masks[s * kMaxHidden + i];
        }

        if (j < post) {
            const float* sample_r = r_buf + (s * kSteps) * r_stride + j;
            while (mask32) {
                const int t = __ffs(mask32) - 1;
                acc -= sample_r[t * r_stride];
                mask32 &= mask32 - 1;
            }
        }
    }

    if (j < post) {
        sh_red[w][j] = acc;
    }
    __syncthreads();

    if (w == 0 && j < post) {
        const float s01 = sh_red[0][j] + sh_red[1][j];
        const float s23 = sh_red[2][j] + sh_red[3][j];
        const float s45 = sh_red[4][j] + sh_red[5][j];
        const float s67 = sh_red[6][j] + sh_red[7][j];
        const float sum = (s01 + s23) + (s45 + s67);
        const float scale = 1.0f / static_cast<float>(n * kSteps);
        if (i < pre) weights[i * post + j] -= scale * sum;
        else bias[j] -= scale * sum;
    }
}

}  // namespace flylut
