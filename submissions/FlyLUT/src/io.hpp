#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <variant>
#include <vector>

namespace flylut {

using Values = std::variant<std::vector<std::int64_t>, std::vector<double>>;

struct TextArray {
    std::string name;
    std::vector<std::size_t> shape;  // Empty for a scalar.
    Values values;                  // Contiguous, in row-major order.
};

std::vector<TextArray> read_text(const std::filesystem::path& path);
void write_text(const std::filesystem::path& path, const std::vector<TextArray>& arrays);

}  // namespace flylut
