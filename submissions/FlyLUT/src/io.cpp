#include "io.hpp"

#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace flylut {
namespace {

inline bool whitespace(char c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

inline void skip_space(const char*& ptr, const char* end) {
    while (ptr != end && whitespace(*ptr)) ++ptr;
}

inline std::pair<const char*, const char*> next_token(const char*& ptr, const char* end) {
    skip_space(ptr, end);
    const char* tb = ptr;
    while (ptr != end && !whitespace(*ptr)) ++ptr;
    return {tb, ptr};
}

inline bool is_integer_token(const char* nb, const char* te) {
    if (nb == te) return false;
    const char* p = (*nb == '-') ? nb + 1 : nb;
    if (p == te) return false;
    for (; p != te; ++p) {
        if (*p < '0' || *p > '9') return false;
    }
    return true;
}

template <typename T>
inline T parse_exact(const char* nb, const char* te) {
    T value{};
    const auto res = std::from_chars(nb, te, value);
    if (res.ec != std::errc{} || res.ptr != te) {
        throw std::runtime_error("Invalid numeric token");
    }
    return value;
}

std::string read_entire_file(const std::filesystem::path& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open " + path.string());
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        throw std::runtime_error("Cannot seek " + path.string());
    }
    const long size = std::ftell(fp);
    if (size < 0) {
        std::fclose(fp);
        throw std::runtime_error("Cannot size " + path.string());
    }
    std::rewind(fp);
    std::string contents(static_cast<std::size_t>(size), '\0');
    if (size > 0 && std::fread(contents.data(), 1, contents.size(), fp) != contents.size()) {
        std::fclose(fp);
        throw std::runtime_error("Cannot read " + path.string());
    }
    std::fclose(fp);
    return contents;
}

}  // namespace

std::vector<TextArray> read_text(const std::filesystem::path& path) {
    const std::string contents = read_entire_file(path);
    const char* ptr = contents.data();
    const char* end = ptr + contents.size();
    std::vector<TextArray> arrays;
    skip_space(ptr, end);
    while (ptr != end) {
        const auto [nb, ne] = next_token(ptr, end);
        TextArray array;
        array.name.assign(nb, ne);

        const char* line_end = ptr;
        while (line_end != end && *line_end != '\n') ++line_end;

        std::size_t count = 1;
        while (true) {
            const auto [db, de] = next_token(ptr, line_end);
            if (db == de) break;
            const char* dnb = (*db == '+') ? db + 1 : db;
            if (dnb == de || *dnb == '+' || *dnb == '-') {
                throw std::runtime_error("Invalid dimension token in " + array.name);
            }
            const auto dim = parse_exact<std::size_t>(dnb, de);
            array.shape.push_back(dim);
            count *= dim;
        }
        ptr = (line_end != end) ? line_end + 1 : end;

        std::vector<std::int64_t> ints(count);
        std::vector<double> floats;
        bool integer_mode = true;

        for (std::size_t idx = 0; idx < count; ++idx) {
            const auto [tb, te] = next_token(ptr, end);
            if (tb == te) throw std::runtime_error("Truncated field " + array.name);
            const char* num_start = (*tb == '+') ? tb + 1 : tb;
            if (num_start == te || (*tb == '+' && (*num_start == '+' || *num_start == '-'))) {
                throw std::runtime_error("Invalid numeric token in " + array.name);
            }

            if (integer_mode) {
                if (is_integer_token(num_start, te)) {
                    std::int64_t val = 0;
                    const auto res = std::from_chars(num_start, te, val);
                    if (res.ec == std::errc{} && res.ptr == te) {
                        ints[idx] = val;
                        continue;
                    }
                }
                integer_mode = false;
                floats.resize(count);
                for (std::size_t k = 0; k < idx; ++k) {
                    floats[k] = static_cast<double>(ints[k]);
                }
            }
            floats[idx] = parse_exact<double>(num_start, te);
        }

        if (integer_mode) array.values = std::move(ints);
        else array.values = std::move(floats);
        arrays.push_back(std::move(array));
        skip_space(ptr, end);
    }
    return arrays;
}

void write_text(const std::filesystem::path& path, const std::vector<TextArray>& arrays) {
    std::string buffer;
    buffer.reserve(65536);

    char tmp[64];
    for (const auto& array : arrays) {
        buffer.append(array.name);
        for (const auto dim : array.shape) {
            buffer.push_back(' ');
            const auto res = std::to_chars(tmp, tmp + sizeof(tmp), dim);
            if (res.ec != std::errc{}) throw std::runtime_error("Failed to format dimension");
            buffer.append(tmp, res.ptr);
        }
        buffer.push_back('\n');

        const std::size_t width = array.shape.empty() ? 1 : array.shape.back();
        std::visit([&](const auto& values) {
            using Elem = typename std::decay_t<decltype(values)>::value_type;
            for (std::size_t i = 0; i < values.size(); ++i) {
                if constexpr (std::is_same_v<Elem, std::int64_t>) {
                    const auto res = std::to_chars(tmp, tmp + sizeof(tmp), values[i]);
                    if (res.ec != std::errc{}) throw std::runtime_error("Failed to format integer");
                    buffer.append(tmp, res.ptr);
                } else {
                    const auto res = std::to_chars(tmp, tmp + sizeof(tmp), values[i]);
                    if (res.ec != std::errc{}) throw std::runtime_error("Failed to format double");
                    bool has_float_marker = false;
                    for (const char* p = tmp; p != res.ptr; ++p) {
                        const char c = *p;
                        if (c == '.' || c == 'e' || c == 'E' || c == 'n' || c == 'N' ||
                            c == 'i' || c == 'I') {
                            has_float_marker = true;
                            break;
                        }
                    }
                    buffer.append(tmp, res.ptr);
                    if (!has_float_marker) buffer.append(".0");
                }
                buffer.push_back((i + 1) % width == 0 ? '\n' : ' ');
            }
        }, array.values);
    }

    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot open " + path.string());
    if (!buffer.empty() && std::fwrite(buffer.data(), 1, buffer.size(), fp) != buffer.size()) {
        std::fclose(fp);
        throw std::runtime_error("Cannot write " + path.string());
    }
    if (std::fclose(fp) != 0) throw std::runtime_error("Cannot close " + path.string());
}

}  // namespace flylut
