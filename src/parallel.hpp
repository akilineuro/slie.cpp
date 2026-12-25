#pragma once
#include <cstddef>
#include <functional>

namespace slie::cpu {
// Caller participates. Tasks operate on disjoint, contiguous output rows.
void parallel_rows(std::size_t rows, const std::function<void(std::size_t,std::size_t)>& task);
std::size_t thread_count();
}
