#define SLIE_DISCRETE_HOST
#include <cstddef>
static thread_local std::size_t forward_groups=0;
std::size_t host_forward_groups() { return forward_groups; }
#include "sequence.inc"

void fail_host_download(std::size_t nth) { slie::discrete::fail_download=nth; }
