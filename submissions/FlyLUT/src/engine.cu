#include "engine.hpp"
#include "forward.cuh"
#include "gradient.cuh"
#include "predict.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace flylut {
namespace {

constexpr std::size_t kSliceAlign = 256;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

template <typename T>
std::size_t add_slice(std::size_t& offset, std::size_t count) {
    offset = align_up(offset, kSliceAlign);
    const std::size_t start = offset;
    offset += count * sizeof(T);
    return start;
}

__global__ void build_weight_lut_kernel(
    const float* w0, const float* w1,
    int inputs, int hidden, int outputs,
    float* lut0, float* lut1) {
    build_weight_lut_group(w0, w1, inputs, hidden, outputs, lut0, lut1);
}

__global__ void advance_offset_kernel(int* offset_ptr, int stride) {
    *offset_ptr += stride;
}

void launch_batch(const TrainParams& params, int start, int n,
                  const int* batch_order, const int* epoch_offset_ptr,
                  cudaStream_t stream) {
    const int groups_0 = (params.inputs + kLutBits - 1) / kLutBits;
    const int groups_1 = (params.hidden + kLutBits - 1) / kLutBits;
    build_weight_lut_kernel<<<groups_0 + groups_1, 32, 0, stream>>>(
        params.w0, params.w1, params.inputs, params.hidden, params.outputs,
        params.lut0, params.lut1);
    check_cuda(cudaGetLastError(), "build_weight_lut_kernel launch");

    forward_reverse_kernel<<<n, 32, 0, stream>>>(
        params, start, n, batch_order, epoch_offset_ptr);
    check_cuda(cudaGetLastError(), "forward_reverse_kernel launch");

    const int total_rows = (params.inputs + 1) + (params.hidden + 1);
    gradient_sgd_kernel<<<total_rows, dim3(32, kGradWarps), 0, stream>>>(
        params, start, n, batch_order, epoch_offset_ptr);
    check_cuda(cudaGetLastError(), "gradient_sgd_kernel launch");
}

std::size_t compute_arena_layout(
    int batch_capacity, int max_train_samples, int max_val_samples,
    int inputs, int hidden, int outputs, std::size_t max_order_elements) {
    if (batch_capacity <= 0 || max_train_samples <= 0 || max_val_samples <= 0 ||
        inputs <= 0 || inputs > kMaxInputs ||
        hidden <= 0 || hidden > kMaxHidden ||
        outputs <= 0 || outputs > kMaxOutputs) {
        throw std::invalid_argument("Invalid Engine network or capacity dimensions");
    }
    std::size_t offset = 0;
    const std::size_t total_params =
        static_cast<std::size_t>(inputs) * hidden + hidden +
        static_cast<std::size_t>(hidden) * outputs + outputs;
    add_slice<float>(offset, total_params);
    add_slice<float>(offset, static_cast<std::size_t>(kMaxGroups0) * kLutEntries * kMaxHidden);
    add_slice<float>(offset, static_cast<std::size_t>(kMaxGroups1) * kLutEntries * kMaxOutputs);
    add_slice<float>(offset, static_cast<std::size_t>(max_train_samples) * inputs);
    add_slice<std::uint64_t>(offset, static_cast<std::size_t>(max_train_samples) * kSteps);
    add_slice<std::uint32_t>(offset, static_cast<std::size_t>(max_train_samples) * kMaxInputs);
    add_slice<int>(offset, static_cast<std::size_t>(max_train_samples));
    if (max_order_elements > 0) add_slice<int>(offset, max_order_elements);
    add_slice<int>(offset, 1);
    add_slice<float>(offset, static_cast<std::size_t>(max_val_samples) * inputs);
    add_slice<std::uint64_t>(offset, static_cast<std::size_t>(max_val_samples) * kSteps);
    add_slice<int>(offset, static_cast<std::size_t>(max_val_samples) * outputs);
    add_slice<int>(offset, static_cast<std::size_t>(max_val_samples));
    add_slice<std::uint32_t>(offset, static_cast<std::size_t>(batch_capacity) * kMaxHidden);
    add_slice<float>(offset, static_cast<std::size_t>(batch_capacity) * kSteps * kMaxHidden);
    add_slice<float>(offset, static_cast<std::size_t>(batch_capacity) * kSteps * kMaxOutputs);
    add_slice<float>(offset, static_cast<std::size_t>(batch_capacity));
    add_slice<float>(offset, 1);
    return align_up(offset, kSliceAlign);
}

}  // namespace

void init_cuda_device() {
    static std::once_flag once;
    std::call_once(once, []() {
        check_cuda(cudaSetDevice(0), "select CUDA device 0");
        check_cuda(cudaFree(nullptr), "initialize CUDA context");
    });
}

DeviceArena::DeviceArena(std::size_t bytes) : bytes_(bytes) {
    if (bytes == 0) throw std::invalid_argument("DeviceArena requires positive size");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&base_), bytes_), "cudaMalloc arena");
}

DeviceArena::~DeviceArena() {
    cudaFree(base_);
}

Engine::Engine(int batch_capacity, int max_train_samples, int max_val_samples,
               int inputs, int hidden, int outputs, std::size_t order_elements)
    : batch_capacity_(batch_capacity),
      max_train_samples_(max_train_samples),
      max_val_samples_(max_val_samples),
      inputs_(inputs),
      hidden_(hidden),
      outputs_(outputs),
      max_order_elements_(order_elements),
      arena_(compute_arena_layout(batch_capacity, max_train_samples, max_val_samples,
                                  inputs, hidden, outputs, order_elements)) {
    char* base = arena_.data();
    std::size_t offset = 0;
    const std::size_t w0_n = static_cast<std::size_t>(inputs_) * hidden_;
    const std::size_t b0_n = static_cast<std::size_t>(hidden_);
    const std::size_t w1_n = static_cast<std::size_t>(hidden_) * outputs_;
    const std::size_t b1_n = static_cast<std::size_t>(outputs_);
    total_param_floats_ = w0_n + b0_n + w1_n + b1_n;

    params_base_ = reinterpret_cast<float*>(base + add_slice<float>(offset, total_param_floats_));
    w0_ = params_base_;
    b0_ = w0_ + w0_n;
    w1_ = b0_ + b0_n;
    b1_ = w1_ + w1_n;

    lut0_ = reinterpret_cast<float*>(
        base + add_slice<float>(offset, static_cast<std::size_t>(kMaxGroups0) * kLutEntries * kMaxHidden));
    lut1_ = reinterpret_cast<float*>(
        base + add_slice<float>(offset, static_cast<std::size_t>(kMaxGroups1) * kLutEntries * kMaxOutputs));
    train_pixels_ = reinterpret_cast<float*>(
        base + add_slice<float>(offset, static_cast<std::size_t>(max_train_samples_) * inputs_));
    train_step_masks_ = reinterpret_cast<std::uint64_t*>(
        base + add_slice<std::uint64_t>(offset, static_cast<std::size_t>(max_train_samples_) * kSteps));
    train_unit_masks_ = reinterpret_cast<std::uint32_t*>(
        base + add_slice<std::uint32_t>(offset, static_cast<std::size_t>(max_train_samples_) * kMaxInputs));
    train_labels_ = reinterpret_cast<int*>(
        base + add_slice<int>(offset, static_cast<std::size_t>(max_train_samples_)));
    if (max_order_elements_ > 0) {
        epoch_order_ = reinterpret_cast<int*>(
            base + add_slice<int>(offset, max_order_elements_));
    }
    d_epoch_offset_ = reinterpret_cast<int*>(base + add_slice<int>(offset, 1));
    val_pixels_ = reinterpret_cast<float*>(
        base + add_slice<float>(offset, static_cast<std::size_t>(max_val_samples_) * inputs_));
    val_masks_ = reinterpret_cast<std::uint64_t*>(
        base + add_slice<std::uint64_t>(offset, static_cast<std::size_t>(max_val_samples_) * kSteps));
    val_counts_ = reinterpret_cast<int*>(
        base + add_slice<int>(offset, static_cast<std::size_t>(max_val_samples_) * outputs_));
    val_predictions_ = reinterpret_cast<int*>(
        base + add_slice<int>(offset, static_cast<std::size_t>(max_val_samples_)));
    batch_h_unit_masks_ = reinterpret_cast<std::uint32_t*>(
        base + add_slice<std::uint32_t>(offset, static_cast<std::size_t>(batch_capacity_) * kMaxHidden));
    r_hidden_ = reinterpret_cast<float*>(
        base + add_slice<float>(offset, static_cast<std::size_t>(batch_capacity_) * kSteps * kMaxHidden));
    r_output_ = reinterpret_cast<float*>(
        base + add_slice<float>(offset, static_cast<std::size_t>(batch_capacity_) * kSteps * kMaxOutputs));
    sample_energy_ = reinterpret_cast<float*>(
        base + add_slice<float>(offset, static_cast<std::size_t>(batch_capacity_)));
    mean_energy_ = reinterpret_cast<float*>(
        base + add_slice<float>(offset, 1));
}

void Engine::upload_parameters(const double* w0, const double* b0,
                               const double* w1, const double* b1) {
    std::vector<float> host(total_param_floats_);
    const std::size_t w0_n = static_cast<std::size_t>(inputs_) * hidden_;
    const std::size_t b0_n = static_cast<std::size_t>(hidden_);
    const std::size_t w1_n = static_cast<std::size_t>(hidden_) * outputs_;
    const std::size_t b1_n = static_cast<std::size_t>(outputs_);
    std::size_t pos = 0;
    for (std::size_t i = 0; i < w0_n; ++i) host[pos++] = static_cast<float>(w0[i]);
    for (std::size_t i = 0; i < b0_n; ++i) host[pos++] = static_cast<float>(b0[i]);
    for (std::size_t i = 0; i < w1_n; ++i) host[pos++] = static_cast<float>(w1[i]);
    for (std::size_t i = 0; i < b1_n; ++i) host[pos++] = static_cast<float>(b1[i]);
    check_cuda(cudaMemcpy(params_base_, host.data(), host.size() * sizeof(float),
                          cudaMemcpyHostToDevice), "upload parameters");
}

void Engine::encode_training_inputs(int n_samples, const double* pixels,
                                    const std::int64_t* labels,
                                    const std::int64_t* order, std::size_t order_count) {
    if (n_samples <= 0 || n_samples > max_train_samples_) {
        throw std::invalid_argument("Invalid training sample count");
    }
    const std::size_t pixel_count = static_cast<std::size_t>(n_samples) * inputs_;
    std::vector<float> host_pixels(pixel_count);
    for (std::size_t i = 0; i < pixel_count; ++i) host_pixels[i] = static_cast<float>(pixels[i]);
    std::vector<int> host_labels(n_samples);
    for (int i = 0; i < n_samples; ++i) host_labels[i] = static_cast<int>(labels[i]);

    check_cuda(cudaMemcpy(train_pixels_, host_pixels.data(), pixel_count * sizeof(float),
                          cudaMemcpyHostToDevice), "upload training pixels");
    check_cuda(cudaMemcpy(train_labels_, host_labels.data(),
                          static_cast<std::size_t>(n_samples) * sizeof(int),
                          cudaMemcpyHostToDevice), "upload training labels");
    if (order != nullptr && order_count > 0) {
        if (order_count > max_order_elements_) {
            throw std::invalid_argument("epoch_order exceeds Engine allocation");
        }
        std::vector<int> host_order(order_count);
        for (std::size_t i = 0; i < order_count; ++i) host_order[i] = static_cast<int>(order[i]);
        check_cuda(cudaMemcpy(epoch_order_, host_order.data(), order_count * sizeof(int),
                              cudaMemcpyHostToDevice), "upload epoch_order");
        has_order_ = true;
    } else {
        has_order_ = false;
    }

    encode_inputs_kernel<<<n_samples, 32>>>(
        train_pixels_, n_samples, inputs_, train_step_masks_, train_unit_masks_);
    check_cuda(cudaGetLastError(), "encode training inputs launch");
}

void Engine::train_epochs(int epochs, int n_samples, float* out_energy) {
    if (epochs <= 0) return;
    if (n_samples <= 0 || n_samples > max_train_samples_) {
        throw std::invalid_argument("Invalid training sample count");
    }
    const int batches_per_epoch = (n_samples + batch_capacity_ - 1) / batch_capacity_;

    if (epochs > 1 && out_energy == nullptr && has_order_) {
        init_cuda_device();
        TrainParams params{
            n_samples, inputs_, hidden_, outputs_, 0,
            train_step_masks_, train_unit_masks_, train_labels_,
            w0_, b0_, w1_, b1_, lut0_, lut1_,
            batch_h_unit_masks_, r_hidden_, r_output_,
            sample_energy_, mean_energy_
        };

        // Replay on the default stream, in order after encode_inputs_kernel.
        constexpr cudaStream_t replay_stream = nullptr;
        cudaStream_t capture_stream = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        try {
            check_cuda(cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking), "create graph capture stream");
            check_cuda(cudaMemsetAsync(d_epoch_offset_, 0, sizeof(int), replay_stream), "reset epoch offset");
            check_cuda(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeGlobal), "begin graph capture");

            for (int start = 0; start < n_samples; start += batch_capacity_) {
                const int n = std::min(batch_capacity_, n_samples - start);
                launch_batch(params, start, n, epoch_order_ + start, d_epoch_offset_, capture_stream);
            }
            advance_offset_kernel<<<1, 1, 0, capture_stream>>>(d_epoch_offset_, n_samples);
            check_cuda(cudaGetLastError(), "advance_offset_kernel launch");

            check_cuda(cudaStreamEndCapture(capture_stream, &graph), "end graph capture");
            check_cuda(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
                       "instantiate epoch graph");
            for (int e = 0; e < epochs; ++e) {
                check_cuda(cudaGraphLaunch(graph_exec, replay_stream), "launch epoch graph");
            }
            check_cuda(cudaStreamSynchronize(replay_stream), "synchronize epoch graph");
        } catch (...) {
            if (graph_exec) cudaGraphExecDestroy(graph_exec);
            if (graph) cudaGraphDestroy(graph);
            if (capture_stream) cudaStreamDestroy(capture_stream);
            throw;
        }
        cudaGraphExecDestroy(graph_exec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(capture_stream);
        return;
    }

    init_cuda_device();
    const int* order_ptr = has_order_ ? epoch_order_ : nullptr;
    TrainParams params{
        n_samples, inputs_, hidden_, outputs_,
        out_energy != nullptr ? 1 : 0,
        train_step_masks_, train_unit_masks_, train_labels_,
        w0_, b0_, w1_, b1_, lut0_, lut1_,
        batch_h_unit_masks_, r_hidden_, r_output_,
        sample_energy_, mean_energy_
    };

    for (int b = 0; b < epochs * batches_per_epoch; ++b) {
        const int epoch = b / batches_per_epoch;
        const int batch_in_epoch = b % batches_per_epoch;
        const int start = batch_in_epoch * batch_capacity_;
        const int n = std::min(batch_capacity_, n_samples - start);
        const int* batch_order = order_ptr ? (order_ptr + epoch * n_samples + start) : nullptr;
        launch_batch(params, start, n, batch_order, nullptr, nullptr);
    }

    if (out_energy != nullptr) {
        check_cuda(cudaMemcpy(out_energy, mean_energy_, sizeof(float), cudaMemcpyDeviceToHost),
                   "download mean energy");
    }
}

void Engine::predict(int n_samples, const double* pixels,
                     std::int64_t* out_predictions, std::int64_t* out_counts) {
    if (n_samples <= 0 || n_samples > max_val_samples_) {
        throw std::invalid_argument("Invalid validation sample count");
    }
    const std::size_t pixel_count = static_cast<std::size_t>(n_samples) * inputs_;
    std::vector<float> host_pixels(pixel_count);
    for (std::size_t i = 0; i < pixel_count; ++i) host_pixels[i] = static_cast<float>(pixels[i]);

    check_cuda(cudaMemcpy(val_pixels_, host_pixels.data(), pixel_count * sizeof(float),
                          cudaMemcpyHostToDevice), "upload validation pixels");
    encode_inputs_kernel<<<n_samples, 32>>>(
        val_pixels_, n_samples, inputs_, val_masks_, nullptr);
    check_cuda(cudaGetLastError(), "encode validation inputs launch");

    const int groups_0 = (inputs_ + kLutBits - 1) / kLutBits;
    const int groups_1 = (hidden_ + kLutBits - 1) / kLutBits;
    build_weight_lut_kernel<<<groups_0 + groups_1, 32>>>(
        w0_, w1_, inputs_, hidden_, outputs_, lut0_, lut1_);
    check_cuda(cudaGetLastError(), "build_weight_lut_kernel inference launch");

    int* counts_dev = out_counts != nullptr ? val_counts_ : nullptr;
    int* preds_dev = out_predictions != nullptr ? val_predictions_ : nullptr;
    free_inference_kernel<<<n_samples, 32>>>(
        val_masks_, lut0_, b0_, lut1_, b1_, inputs_, hidden_, outputs_, counts_dev, preds_dev);
    check_cuda(cudaGetLastError(), "free_inference_kernel launch");

    if (out_predictions != nullptr) {
        std::vector<int> preds(n_samples);
        check_cuda(cudaMemcpy(preds.data(), val_predictions_,
                              static_cast<std::size_t>(n_samples) * sizeof(int),
                              cudaMemcpyDeviceToHost),
                   "download predictions");
        for (int i = 0; i < n_samples; ++i) out_predictions[i] = preds[i];
    }
    if (out_counts != nullptr) {
        std::vector<int> counts(static_cast<std::size_t>(n_samples) * outputs_);
        check_cuda(cudaMemcpy(counts.data(), val_counts_,
                              counts.size() * sizeof(int),
                              cudaMemcpyDeviceToHost),
                   "download counts");
        for (std::size_t i = 0; i < counts.size(); ++i) out_counts[i] = counts[i];
    }
}

ParameterSnapshot Engine::download_parameters() const {
    std::vector<float> host(total_param_floats_);
    check_cuda(cudaMemcpy(host.data(), params_base_, host.size() * sizeof(float),
                          cudaMemcpyDeviceToHost), "download parameters");
    const std::size_t w0_n = static_cast<std::size_t>(inputs_) * hidden_;
    const std::size_t b0_n = static_cast<std::size_t>(hidden_);
    const std::size_t w1_n = static_cast<std::size_t>(hidden_) * outputs_;
    const std::size_t b1_n = static_cast<std::size_t>(outputs_);
    ParameterSnapshot snap;
    auto it = host.begin();
    snap.w0.assign(it, it + w0_n); it += w0_n;
    snap.b0.assign(it, it + b0_n); it += b0_n;
    snap.w1.assign(it, it + w1_n); it += w1_n;
    snap.b1.assign(it, it + b1_n);
    return snap;
}

}  // namespace flylut
