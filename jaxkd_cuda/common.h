// common.h
#pragma once

#include <cuda_runtime.h>

template <int N_DIM>
__forceinline__ __device__ float compute_square_distance(
    const float* point_a, // (d,)
    const float* point_b // (d,)
) {
    float dist = 0.0f;
    #pragma unroll
    for (int i = 0; i < N_DIM; ++i) {
        float diff = point_a[i] - point_b[i];
        dist += diff * diff;
    }
    return dist;
}

__host__ __device__ uint32_t floored_log2(uint32_t x) {
    return (x > 0) ? 31 - __builtin_clz(x) : 0;  // returns 0 for x = 0
}

__host__ __device__ uint64_t floored_log2(uint64_t x) {
    return (x > 0) ? 63 - __builtin_clzll(x) : 0;  // returns 0 for x = 0
}