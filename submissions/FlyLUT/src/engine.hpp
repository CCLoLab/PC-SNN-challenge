#pragma once

#include "neuron.cuh"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace flylut {

void init_cuda_device();

class DeviceArena {
public:
    explicit DeviceArena(std::size_t bytes);
    ~DeviceArena();
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

    char* data() { return base_; }
    const char* data() const { return base_; }
    std::size_t size() const { return bytes_; }

private:
    char* base_ = nullptr;
    std::size_t bytes_ = 0;
};

struct ParameterSnapshot {
    std::vector<float> w0;
    std::vector<float> b0;
    std::vector<float> w1;
    std::vector<float> b1;
};

class Engine {
public:
    Engine(int batch_capacity, int max_train_samples, int max_val_samples,
           int inputs, int hidden, int outputs, std::size_t order_elements);

    void upload_parameters(const double* w0, const double* b0,
                           const double* w1, const double* b1);

    void encode_training_inputs(int n_samples, const double* pixels,
                                const std::int64_t* labels,
                                const std::int64_t* order, std::size_t order_count);

    void train_epochs(int epochs, int n_samples, float* out_energy = nullptr);

    void predict(int n_samples, const double* pixels,
                 std::int64_t* out_predictions, std::int64_t* out_counts = nullptr);

    ParameterSnapshot download_parameters() const;

private:
    int batch_capacity_;
    int max_train_samples_;
    int max_val_samples_;
    int inputs_;
    int hidden_;
    int outputs_;
    std::size_t max_order_elements_;
    bool has_order_ = false;

    DeviceArena arena_;

    // Contiguous parameter slice (w0, b0, w1, b1 packed consecutively).
    float* params_base_ = nullptr;
    std::size_t total_param_floats_ = 0;
    float* w0_ = nullptr;
    float* b0_ = nullptr;
    float* w1_ = nullptr;
    float* b1_ = nullptr;

    // 256-byte aligned slices in DeviceArena.
    float* lut0_ = nullptr;
    float* lut1_ = nullptr;
    float* train_pixels_ = nullptr;
    std::uint64_t* train_step_masks_ = nullptr;
    std::uint32_t* train_unit_masks_ = nullptr;
    int* train_labels_ = nullptr;
    int* epoch_order_ = nullptr;
    int* d_epoch_offset_ = nullptr;
    float* val_pixels_ = nullptr;
    std::uint64_t* val_masks_ = nullptr;
    int* val_counts_ = nullptr;
    int* val_predictions_ = nullptr;
    std::uint32_t* batch_h_unit_masks_ = nullptr;
    float* r_hidden_ = nullptr;
    float* r_output_ = nullptr;
    float* sample_energy_ = nullptr;
    float* mean_energy_ = nullptr;
};

}  // namespace flylut
