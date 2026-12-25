#pragma once
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace slie::detail {
// The AppleClang 17 library only provides integral from_chars overloads.
// Keep CLI and edit-plan decimals independent of the process locale.
inline float parse_float(std::string_view token) {
    if (token.empty() || token.front() == '+' ||
        token.find_first_not_of("0123456789.eE+-") != std::string_view::npos)
        throw std::invalid_argument("expected a decimal value");
    std::istringstream input{std::string(token)};
    input.imbue(std::locale::classic());
    float value{};
    if (!(input >> std::noskipws >> value) || !input.eof() || !std::isfinite(value))
        throw std::invalid_argument("invalid numeric value");
    const auto mantissa = token.substr(0, token.find_first_of("eE"));
    if (value == 0 && mantissa.find_first_of("123456789") != std::string_view::npos)
        throw std::invalid_argument("numeric value underflow");
    return value;
}
}
