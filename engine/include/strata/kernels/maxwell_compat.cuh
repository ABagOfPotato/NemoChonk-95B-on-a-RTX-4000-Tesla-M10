// include/strata/kernels/maxwell_compat.cuh - HomeAI M10 port: helpers for compute capability 5.0 (GM107).
//
// double atomicAdd exists from sm_60 (Pascal).  Maxwell has no double atomics, but it has the
// 64-bit atomicCAS the classic pre-Pascal fallback needs (shared memory included), so the
// accumulation keeps double precision on sm_50.
#pragma once
#include <cuda_runtime.h>

__device__ __forceinline__ double atomic_add_double(double* address, double val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
    unsigned long long* a = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *a, assumed;
    do {
        assumed = old;
        old = atomicCAS(a, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#else
    return atomicAdd(address, val);
#endif
}
