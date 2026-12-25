#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#if defined(SLIE_DISCRETE_HOST)
#include "../parallel.hpp"
#define SLIE_DEVICE
#elif defined(SLIE_CUDA)
#include <cuda_runtime.h>
#define SLIE_RT(fn) cuda##fn
#define SLIE_DEVICE __device__
#elif defined(SLIE_HIP)
#include <hip/hip_runtime.h>
#define SLIE_RT(fn) hip##fn
#define SLIE_DEVICE __device__
#else
#error "Choose a discrete backend"
#endif

namespace slie::discrete {
using std::size_t;
constexpr unsigned lanes=128;

#if defined(SLIE_DISCRETE_HOST)
inline void synchronize() {}
inline void* allocate(size_t n) {
    if (auto* ptr=std::malloc(n)) return ptr;
    throw std::bad_alloc();
}
inline void release(void* ptr) noexcept { std::free(ptr); }
inline void upload(void* dst,const void* src,size_t n) { std::memcpy(dst,src,n); }
// Host verification only. Exercise rollback after earlier groups have run.
inline thread_local size_t fail_download=0;
inline void download(void* dst,const void* src,size_t n) {
    if (fail_download && !--fail_download) throw std::runtime_error("injected download failure");
    std::memcpy(dst,src,n);
}
template<class Op> void launch(size_t n,Op op) {
    for (size_t i=0;i<n;++i) op(i);
}
#else
inline void check(SLIE_RT(Error_t) status,const char* operation) {
    if (status!=SLIE_RT(Success))
        throw std::runtime_error(std::string(operation)+": "+SLIE_RT(GetErrorString)(status));
}
inline void synchronize() { check(SLIE_RT(StreamSynchronize)(nullptr),"prefill synchronization"); }
inline void* allocate(size_t n) {
    void* ptr=nullptr;
    check(SLIE_RT(Malloc)(&ptr,n),"device allocation");
    return ptr;
}
inline void release(void* ptr) noexcept { if (ptr) SLIE_RT(Free)(ptr); }
inline void upload(void* dst,const void* src,size_t n) {
    check(SLIE_RT(Memcpy)(dst,src,n,SLIE_RT(MemcpyHostToDevice)),"upload");
}
inline void download(void* dst,const void* src,size_t n) {
    check(SLIE_RT(Memcpy)(dst,src,n,SLIE_RT(MemcpyDeviceToHost)),"download");
}
template<class Op> __global__ void elementwise(size_t n,Op op) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<n) op(i);
}
template<class Op> void launch(size_t n,Op op) {
    if (!n || n>size_t(0x7fffffff)*lanes) throw std::length_error("invalid device grid");
    elementwise<<<unsigned((n+lanes-1)/lanes),lanes>>>(n,op);
    check(SLIE_RT(GetLastError)(),"elementwise launch");
}
#endif

inline size_t product(size_t a,size_t b) {
    if (!a || !b || a>size_t(-1)/b) throw std::length_error("invalid device allocation extent");
    return a*b;
}
struct Buffer {
    void* data;
    explicit Buffer(size_t bytes):data(allocate(bytes)) {}
    ~Buffer() { release(data); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    float* floats() const {return static_cast<float*>(data);}
};
}
