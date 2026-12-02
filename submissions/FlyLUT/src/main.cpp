#include "eligibility_probe.cuh"
#include "engine.hpp"
#include "io.hpp"

#include <algorithm>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace flylut;
using Arrays = std::vector<TextArray>;
using Integers = std::vector<std::int64_t>;
using Doubles = std::vector<double>;

template <typename T = double>
const std::vector<T>& field(const Arrays& arrays, const char* name) {
    const auto it = std::find_if(arrays.begin(), arrays.end(),
                                 [name](const TextArray& a) { return a.name == name; });
    if (it == arrays.end()) throw std::runtime_error(std::string("Missing field ") + name);
    return std::get<std::vector<T>>(it->values);
}

const TextArray& array_meta(const Arrays& arrays, const char* name) {
    const auto it = std::find_if(arrays.begin(), arrays.end(),
                                 [name](const TextArray& a) { return a.name == name; });
    if (it == arrays.end()) throw std::runtime_error(std::string("Missing field ") + name);
    return *it;
}

void append_parameters(Arrays& result, const ParameterSnapshot& snap,
                       int inputs, int hidden, int outputs,
                       const std::string& prefix) {
    const std::size_t i = static_cast<std::size_t>(inputs);
    const std::size_t h = static_cast<std::size_t>(hidden);
    const std::size_t o = static_cast<std::size_t>(outputs);
    result.push_back({prefix + "weight_0", {i, h}, Doubles(snap.w0.begin(), snap.w0.end())});
    result.push_back({prefix + "bias_0", {h}, Doubles(snap.b0.begin(), snap.b0.end())});
    result.push_back({prefix + "weight_1", {h, o}, Doubles(snap.w1.begin(), snap.w1.end())});
    result.push_back({prefix + "bias_1", {o}, Doubles(snap.b1.begin(), snap.b1.end())});
}

Arrays check(const Arrays& data) {
    const auto probe = eligibility_probe(field(data, "charge"), field(data, "pre"), field(data, "error"));
    Arrays result{
        {"spikes", {4, 2}, Integers(probe.spikes.begin(), probe.spikes.end())},
        {"voltage", {4, 2}, Doubles(probe.voltage.begin(), probe.voltage.end())},
        {"eligibility", {4, 3, 2}, Doubles(probe.eligibility.begin(), probe.eligibility.end())},
        {"gradient_sum", {3, 2}, Doubles(probe.gradient_sum.begin(), probe.gradient_sum.end())}
    };

    const auto& x = field(data, "small_x");
    const auto& y = field<std::int64_t>(data, "small_y");
    const int n_small = static_cast<int>(y.size());

    Engine model(n_small, n_small, n_small, 3, 2, 2, 0);
    model.upload_parameters(field(data, "weight_0").data(), field(data, "bias_0").data(),
                            field(data, "weight_1").data(), field(data, "bias_1").data());
    model.encode_training_inputs(n_small, x.data(), y.data(), nullptr, 0);

    float small_energy = 0.0f;
    model.train_epochs(1, n_small, &small_energy);
    result.push_back({"small_energy", {}, Doubles{static_cast<double>(small_energy)}});
    append_parameters(result, model.download_parameters(), 3, 2, 2, "updated_");

    Integers dummy_predictions(n_small);
    Integers small_counts(static_cast<std::size_t>(n_small) * 2);
    model.predict(n_small, x.data(), dummy_predictions.data(), small_counts.data());
    result.push_back({"small_counts", {static_cast<std::size_t>(n_small), 2}, std::move(small_counts)});
    return result;
}

Arrays run(const Arrays& data) {
    constexpr int batch_capacity = 64;
    const auto& x_meta = array_meta(data, "x_train");
    const auto& xv_meta = array_meta(data, "x_val");
    const auto& ord_meta = array_meta(data, "epoch_order");
    const auto& w0_meta = array_meta(data, "weight_0");
    const auto& w1_meta = array_meta(data, "weight_1");

    const int n_train = static_cast<int>(x_meta.shape.at(0));
    const int inputs = static_cast<int>(x_meta.shape.at(1));
    const int hidden = static_cast<int>(w0_meta.shape.at(1));
    const int outputs = static_cast<int>(w1_meta.shape.at(1));
    const int epochs = static_cast<int>(ord_meta.shape.at(0));
    const int n_val = static_cast<int>(xv_meta.shape.at(0));

    const auto& x = std::get<Doubles>(x_meta.values);
    const auto& y = field<std::int64_t>(data, "y_train");
    const auto& order = std::get<Integers>(ord_meta.values);
    const auto& x_val = std::get<Doubles>(xv_meta.values);

    if (static_cast<int>(y.size()) != n_train ||
        order.size() != static_cast<std::size_t>(epochs) * static_cast<std::size_t>(n_train)) {
        throw std::runtime_error("Inconsistent training data dimensions");
    }

    Engine model(batch_capacity, n_train, n_val, inputs, hidden, outputs, order.size());
    model.upload_parameters(std::get<Doubles>(w0_meta.values).data(),
                            field(data, "bias_0").data(),
                            std::get<Doubles>(w1_meta.values).data(),
                            field(data, "bias_1").data());
    model.encode_training_inputs(n_train, x.data(), y.data(), order.data(), order.size());
    model.train_epochs(epochs, n_train);

    Arrays result;
    append_parameters(result, model.download_parameters(), inputs, hidden, outputs, "");

    Integers predictions(n_val);
    model.predict(n_val, x_val.data(), predictions.data(), nullptr);
    result.push_back({"predictions", {static_cast<std::size_t>(n_val)}, std::move(predictions)});
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: flylut {check|run} input.txt output.txt\n";
        return 1;
    }
    try {
        const std::string mode = argv[1];
        auto input = std::async(std::launch::async, [path = argv[2]] {
            return flylut::read_text(path);
        });
        flylut::init_cuda_device();
        const auto data = input.get();

        Arrays result;
        if (mode == "check") result = check(data);
        else if (mode == "run") result = run(data);
        else throw std::invalid_argument("Unknown mode: " + mode);
        flylut::write_text(argv[3], result);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
