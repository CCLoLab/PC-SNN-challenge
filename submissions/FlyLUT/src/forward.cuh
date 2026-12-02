#pragma once

#include "encode.cuh"
#include "lut4.cuh"

#include <cstdint>

namespace flylut {

inline constexpr int kGradWarps = 8;

struct ForwardShared {
    float gh[kSteps][kMaxHidden];
    float eh[kSteps][kMaxHidden];
    float gy[kSteps][kMaxOutputs];
    float ey[kSteps][kMaxOutputs];
};

struct TrainParams {
    int n_samples;
    int inputs;
    int hidden;
    int outputs;
    int compute_energy;

    const std::uint64_t* train_step_masks;
    const std::uint32_t* train_unit_masks;
    const int* train_labels;

    float* w0;
    float* b0;
    float* w1;
    float* b1;
    float* lut0;
    float* lut1;

    std::uint32_t* batch_h_unit_masks;
    float* r_hidden;
    float* r_output;
    float* sample_energy;
    float* mean_energy;
};

__global__ void forward_reverse_kernel(
    TrainParams p, int start, int n, const int* batch_order, const int* epoch_offset_ptr) {
    __shared__ ForwardShared sh;

    const int sample = blockIdx.x;
    if (sample >= n) return;
    const int j = threadIdx.x;

    const int* order =
        batch_order ? (epoch_offset_ptr ? batch_order + *epoch_offset_ptr : batch_order) : nullptr;
    const int source = order ? order[sample] : (start + sample);
    const std::uint64_t my_in_mask = p.train_step_masks[source * kSteps + j];
    const int label = p.train_labels[source];

    float vp = 0.0f;
    float vr = 0.0f;
    float vo = 0.0f;
    float eh = 0.0f;
    float ey = 0.0f;
    float feedback = 0.0f;
    float energy = 0.0f;
    std::uint32_t my_h_unit_mask = 0u;

    for (int t = 0; t < kSteps; ++t) {
        const std::uint32_t low =
            __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(my_in_mask), t);
        const std::uint32_t high =
            (p.inputs > 32)
                ? __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(my_in_mask >> 32), t)
                : 0u;

        bool hidden_fired = false;
        if (j < p.hidden) {
            float q = add_lut4(0.0f, low, p.lut0, kMaxHidden, j);
            if (p.inputs > 32) {
                q = add_lut4(q, high, p.lut0 + 8 * kLutEntries * kMaxHidden, kMaxHidden, j);
            }
            q += p.b0[j];
            const auto pred = if_step(vp, q);
            const auto rep = if_step(vr, q + feedback);
            vp = pred.v_next;
            vr = rep.v_next;
            hidden_fired = rep.spike;
            if (hidden_fired) my_h_unit_mask |= (1u << t);
            eh += trace_alpha *
                  (static_cast<float>(hidden_fired) - static_cast<float>(pred.spike) - eh);
            if (p.compute_energy) energy += 0.5f * eh * eh;
            sh.gh[t][j] = surrogate_slope(pred.u);
            sh.eh[t][j] = eh;
        }

        const std::uint32_t active_hidden = __ballot_sync(0xffffffffu, hidden_fired);

        float local_message = 0.0f;
        if (j < p.outputs) {
            const float q =
                add_lut4(0.0f, active_hidden, p.lut1, kMaxOutputs, j) + p.b1[j];
            const auto out = if_step(vo, q);
            vo = out.v_next;
            const float teacher = (t % 4 == 3 && j == label) ? 1.0f : 0.0f;
            ey += trace_alpha * (teacher - static_cast<float>(out.spike) - ey);
            if (p.compute_energy) energy += 0.5f * ey * ey;
            const float slope = surrogate_slope(out.u);
            local_message = ey * slope;
            sh.gy[t][j] = slope;
            sh.ey[t][j] = ey;
        }

        // Unconditional warp-wide shuffle before masking to active hidden units.
        float back = 0.0f;
        for (int k = 0; k < p.outputs; ++k) {
            const float msg = __shfl_sync(0xffffffffu, local_message, k);
            if (j < p.hidden) back += msg * p.w1[j * p.outputs + k];
        }
        if (j < p.hidden) {
            feedback = fminf(0.5f, fmaxf(-0.5f, 8.0f * back - 0.25f * eh));
        }
    }

    if (j < p.hidden) {
        p.batch_h_unit_masks[sample * kMaxHidden + j] = my_h_unit_mask;
    }

    if (p.compute_energy) {
        for (int delta = 16; delta > 0; delta /= 2) {
            energy += __shfl_down_sync(0xffffffffu, energy, delta);
        }
        if (j == 0) p.sample_energy[sample] = energy;
    }

    __syncwarp(0xffffffffu);

    float zh = 0.0f;
    float rh = 0.0f;
    float zy = 0.0f;
    float ry = 0.0f;
    for (int t = kSteps - 1; t >= 0; --t) {
        const int pair = sample * kSteps + t;
        if (j < p.hidden) {
            const float g = sh.gh[t][j];
            zh = sh.eh[t][j] + (1.0f - trace_alpha) * zh;
            rh = trace_alpha * g * zh + (1.0f - g) * rh;
            p.r_hidden[pair * kMaxHidden + j] = rh;
        }
        if (j < p.outputs) {
            const float g = sh.gy[t][j];
            zy = sh.ey[t][j] + (1.0f - trace_alpha) * zy;
            ry = trace_alpha * g * zy + (1.0f - g) * ry;
            p.r_output[pair * kMaxOutputs + j] = ry;
        }
    }
}

}  // namespace flylut
