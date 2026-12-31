#pragma once
#include <gpukc.h>

#if defined(__CUDACC__)
#define HD       __host__ __device__
#define HD_FAST  __host__ __device__ __forceinline__
#define HD_STAGE __host__ __device__ __noinline__
#define KERNEL   __global__
#elif defined(__HIP__) || defined(__HIPCC__)
#define HD       __attribute__((host, device))
#define HD_FAST  __attribute__((host, device, always_inline)) inline
#define HD_STAGE __attribute__((host, device, noinline))
#define KERNEL   __attribute__((global))
#else
#define HD
#define HD_FAST  __attribute__((always_inline)) inline
#define HD_STAGE
#define KERNEL
#endif

namespace gpukc {

HD_FAST uint32_t gpu_tid() {
#if defined(__CUDA_ARCH__)
    return blockIdx.x * blockDim.x + threadIdx.x;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() + __builtin_amdgcn_workitem_id_x();
#else
    return 0;
#endif
}

HD_FAST uint64_t gpu_atomic_add64(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__)
    return uint64_t(atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v)));
#else
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}

HD_FAST uint32_t ctz64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return x ? uint32_t(__ffsll(static_cast<long long>(x)) - 1) : 64u;
#else
    return x ? uint32_t(__builtin_ctzll(x)) : 64u;
#endif
}

HD_FAST void mem_zero(void* dst, size_t n) { uint8_t* d = static_cast<uint8_t*>(dst); for (size_t i = 0; i < n; ++i) d[i] = 0; }
HD_FAST bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
HD_FAST bool is_dig(char c) { return c >= '0' && c <= '9'; }
HD_FAST bool is_hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
HD_FAST bool is_id(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '$' || c == '%'; }
HD_FAST uint32_t hex_v(char c) { return c <= '9' ? uint32_t(c - '0') : (c <= 'F' ? uint32_t(c - 'A' + 10) : uint32_t(c - 'a' + 10)); }

HD_FAST bool sv_eq(const char* a, uint32_t al, const char* b) {
    uint32_t i = 0;
    while (i < al && b[i]) { if (a[i] != b[i]) return false; ++i; }
    return i == al && b[i] == 0;
}
HD_FAST bool sv_eq2(const char* a, uint32_t al, const char* b, uint32_t bl) {
    if (al != bl) return false;
    for (uint32_t i = 0; i < al; ++i) if (a[i] != b[i]) return false;
    return true;
}
HD_FAST uint32_t fnv1a(const char* s, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; ++i) h = (h ^ uint8_t(s[i])) * 16777619u;
    return h;
}

} // namespace gpukc
