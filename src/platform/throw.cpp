// src/platform/throw.cpp - standard exceptions with a printf-style message (throw.hpp).
// Tempest: no basalt/log_text.hpp, so the message is formatted here with vsnprintf.
#include "basalt/throw.hpp"

#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace basalt {
namespace {

std::string formatted(const char* fmt, std::va_list ap) {
    char buf[512];
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    if (n >= 0 && (size_t) n < sizeof(buf)) return std::string(buf, (size_t) n);
    if (n < 0) return std::string(fmt);
    std::string text((size_t) n, '\0');
    std::vsnprintf(text.data(), (size_t) n + 1, fmt, ap);
    return text;
}

}  // namespace

void throw_runtime(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    const std::string text = formatted(fmt, ap);
    va_end(ap);
    throw std::runtime_error(text);
}

void throw_invalid(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    const std::string text = formatted(fmt, ap);
    va_end(ap);
    throw std::invalid_argument(text);
}

}  // namespace basalt
