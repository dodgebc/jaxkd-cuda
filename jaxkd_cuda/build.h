// build.h
#pragma once

#include <cmath>
#include <cuda_runtime.h>
#include "common.h"
#include <cub/cub.cuh>

// The algorithm is derived from Wald, 2022: https://arxiv.org/abs/2211.00120
// There is an existing implementation here: https://github.com/ingowald/cudaKDTree
// Main differences:
//  - Location of points is tracked with an index array, for memory efficiency when access to original order is needed
//  - Split dimension is along dimension with largest spread in points, rather largest bounding box size


// tree math

__forceinline__ __host__ __device__ size_t tree_size(size_t n_levels) {
    return (size_t(1) << n_levels) - 1;
}

__forceinline__ __device__ size_t segment_offset(size_t i, size_t level, size_t n_levels, size_t n_points) {
    size_t height = n_levels - level - 1;
    size_t max_leaf = n_points - tree_size(n_levels - 1);
    size_t n_leaf = min(i * (1 << height), max_leaf);
    return i * tree_size(height) + n_leaf + tree_size(level);
}

__forceinline__ __device__ size_t inv_segment_offset(size_t offset, size_t level, size_t n_levels, size_t n_points) {
    size_t height = n_levels - level - 1;
    size_t max_leaf = n_points - tree_size(n_levels - 1);
    size_t sub1 = tree_size(level) + max_leaf;
    size_t sub2 = tree_size(level);
    size_t i1 = offset >= sub1 ? (offset - sub1) / tree_size(height) : 0;
    size_t i2 = offset >= sub2 ? (offset - sub2) / (tree_size(height) + (1 << height)) : 0;
    return max(i1, i2);
}

__forceinline__ __device__ size_t median_index(size_t i, size_t level, size_t n_levels, size_t n_points) {
    size_t height = n_levels - level - 1;
    size_t max_leaf = n_points - tree_size(n_levels - 1);
    size_t n_leaf = min(i * (1 << height) + (1 << (height - 1)), max_leaf);
    return i * tree_size(height) + tree_size(height - 1) + n_leaf + tree_size(level);
}

__forceinline__ __device__ size_t inv_median_index(size_t idx, size_t level, size_t n_levels, size_t n_points) {
    size_t height = n_levels - level - 1;
    size_t max_leaf = n_points - tree_size(n_levels - 1);
    size_t sub1 = tree_size(level) + tree_size(height - 1) + max_leaf;
    size_t sub2 = tree_size(level) + tree_size(height - 1) + (1 << (height - 1));
    size_t i1 = idx >= sub1 ? 1 + (idx - sub1) / tree_size(height) : 0;
    size_t i2 = idx >= sub2 ? 1 + (idx - sub2) / (tree_size(height) + (1 << height)) : 0;
    return max(i1, i2);
}

__forceinline__ __device__ size_t destination_index(size_t idx, size_t level, size_t n_levels, size_t n_points) {
    if (idx < tree_size(level)) return idx;
    size_t inv = inv_median_index(idx, level, n_levels, n_points);
    size_t prev_inv = idx > 0 ? inv_median_index(idx - 1, level, n_levels, n_points) : inv;
    if (inv != prev_inv) return inv + tree_size(level) - 1;
    else return idx - inv + (1 << level);
}

// helper kernels

template <typename T>
__global__ void fill_kernel(T* a, T value, size_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = value;
}

template <typename T>
__global__ void arange_kernel(T* a, size_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = (T)i;
}

__global__ void reorder_indices_kernel(
    const uint32_t* indices,
    uint32_t* new_indices,
    size_t level,
    size_t n_levels,
    size_t n_points
) {
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_points) return;
    size_t dest = destination_index(idx, level, n_levels, n_points);
    new_indices[dest] = indices[idx];
}

__global__ void compute_offsets_kernel(
    uint32_t* offsets,
    size_t level,
    size_t n_levels,
    size_t n_points
) {
    size_t i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= (1 << level) + 1) return;
    size_t offset = segment_offset(i, level, n_levels, n_points);
    offsets[i] = offset;
}

template <int N_DIM>
__global__ void copy_split_dim_kernel(
    const float* points,
    const uint32_t* indices,
    const int8_t* split_dims,
    float* values_along_dim,
    size_t level,
    size_t n_levels,
    size_t n_points
) {
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_points) return;
    int8_t split_dim;
    if (idx < tree_size(level)) {
        split_dim = split_dims[idx];
    } else {
        size_t node = inv_segment_offset(idx, level, n_levels, n_points) + tree_size(level);
        split_dim = split_dims[node];
    }
    values_along_dim[idx] = points[indices[idx] * N_DIM + split_dim];
}

template <int N_DIM>
__global__ void copy_dim_kernel(
    const float* points,
    const uint32_t* indices,
    int8_t dim,
    float* values_along_dim,
    size_t n_points
) {
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_points) return;
    values_along_dim[idx] = points[indices[idx] * N_DIM + dim];
}

template <int N_DIM>
__global__ void update_split_dims(
    const float* new_segment_min,
    const float* new_segment_max,
    float* segment_range,
    int8_t* split_dims,
    int8_t new_split_dim,
    size_t level,
    size_t n_segments
) {
    size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_segments) return;
    float new_segment_range = new_segment_max[idx] - new_segment_min[idx];
    if (new_segment_range > segment_range[idx]) {
        size_t node = tree_size(level) + idx;
        split_dims[node] = new_split_dim;
        segment_range[idx] = new_segment_range;
    }
}

template <int N_DIM>
__host__ void build_tree(
    cudaStream_t stream,
    const float* points,
    uint32_t* indices,
    int8_t* split_dims,
    size_t n_points
) {
    size_t n_levels = floored_log2(n_points) + 1;
    size_t max_segments = 1 << (n_levels - 2);
    size_t temp_storage_bytes = n_points * sizeof(uint32_t); // a bit dangerous, not sure if always correct

    // allocate temporary memory, it's a lot! could reduce with in-place sort
    uint32_t* indices_alt;
    float* values_along_dim;
    float* values_along_dim_alt;
    uint32_t* offsets;
    float* segment_min;
    float* segment_max;
    float* segment_range;
    void* temp_storage;
    cudaMalloc(&indices_alt, n_points * sizeof(uint32_t));
    cudaMalloc(&values_along_dim, n_points * sizeof(float));
    cudaMalloc(&values_along_dim_alt, n_points * sizeof(float));
    cudaMalloc(&offsets, (max_segments + 1) * sizeof(uint32_t));
    cudaMalloc(&segment_min, max_segments * sizeof(float));
    cudaMalloc(&segment_max, max_segments * sizeof(float));
    cudaMalloc(&segment_range, max_segments * sizeof(float));
    cudaMalloc(&temp_storage, temp_storage_bytes);

    // create double buffers for sorting
    cub::DoubleBuffer<float> values_buffer(values_along_dim, values_along_dim_alt);
    cub::DoubleBuffer<uint32_t> indices_buffer(indices, indices_alt);

    // fill indices and split_dims
    size_t n_threads = n_points;
    size_t threads_per_block = 256;
    size_t n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
    arange_kernel<uint32_t><<<n_blocks, threads_per_block, 0, stream>>>(indices_buffer.Current(), n_points);
    fill_kernel<int8_t><<<n_blocks, threads_per_block, 0, stream>>>(split_dims, 0, n_points);

    // loop, MUST ALWAYS HAVE level < n_levels - 1
    for (size_t level = 0; level < n_levels - 1; ++level) {

        // compute offsets
        size_t n_segments = (1 << level);
        n_threads = n_segments + 1;
        n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
        compute_offsets_kernel<<<n_blocks, threads_per_block, 0, stream>>>(offsets, level, n_levels, n_points);

        // compute split dims for this level
        n_threads = n_segments;
        n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
        fill_kernel<float><<<n_blocks, threads_per_block, 0, stream>>>(segment_range, -1.0f, n_segments);
        for (int8_t i = 0; i < N_DIM; ++i) {
            n_threads = n_points;
            n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
            copy_dim_kernel<N_DIM><<<n_blocks, threads_per_block, 0, stream>>>(points, indices_buffer.Current(), i, values_along_dim, n_points);
            cub::DeviceSegmentedReduce::Min(nullptr, temp_storage_bytes, values_along_dim, segment_min, n_segments, offsets, offsets + 1, stream);
            cub::DeviceSegmentedReduce::Min(temp_storage, temp_storage_bytes, values_along_dim, segment_min, n_segments, offsets, offsets + 1, stream);
            cub::DeviceSegmentedReduce::Max(nullptr, temp_storage_bytes, values_along_dim, segment_max, n_segments, offsets, offsets + 1, stream);
            cub::DeviceSegmentedReduce::Max(temp_storage, temp_storage_bytes, values_along_dim, segment_max, n_segments, offsets, offsets + 1, stream);

            n_threads = n_segments;
            n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
            update_split_dims<N_DIM><<<n_blocks, threads_per_block, 0, stream>>>(segment_min, segment_max, segment_range, split_dims, i, level, n_segments);
        }
        // un-optimized, just cycle through dimensions. wouldn't need split_dims array then
        // n_threads = n_segments;
        // n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
        // fill_kernel<int8_t><<<n_blocks, threads_per_block, 0, stream>>>(split_dims + tree_size(level), level % N_DIM, n_segments);

        // copy values along split dimension
        n_threads = n_points;
        n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
        copy_split_dim_kernel<N_DIM><<<n_blocks, threads_per_block, 0, stream>>>(points, indices_buffer.Current(), split_dims, values_along_dim, level, n_levels, n_points);

        // segment sort indices based on values
        cub::DeviceSegmentedSort::SortPairs(nullptr, temp_storage_bytes, values_buffer, indices_buffer, n_points, n_segments, offsets, offsets + 1, stream);
        cub::DeviceSegmentedSort::SortPairs(temp_storage, temp_storage_bytes, values_buffer, indices_buffer, n_points, n_segments, offsets, offsets + 1, stream);

        // select the median in each segment and put in tree order
        n_threads = n_points;
        n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
        reorder_indices_kernel<<<n_blocks, threads_per_block, 0, stream>>>(indices_buffer.Current(), indices_buffer.Alternate(), level, n_levels, n_points);
        indices_buffer.selector ^= 1; // swap buffers

        cudaStreamSynchronize(stream);
    }

    // copy current indices to output
    if (indices_buffer.Current() != indices) {
        cudaMemcpyAsync(indices, indices_buffer.Current(), n_points * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream);
    }

    // fill leaf split_dims with -1
    n_threads = n_points - n_points/2;
    n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
    fill_kernel<int8_t><<<n_blocks, threads_per_block, 0, stream>>>(split_dims + n_points/2, int8_t(-1), n_threads);

    // free temporary memory
    cudaStreamSynchronize(stream);
    cudaFree(indices_alt);
    cudaFree(values_along_dim);
    cudaFree(values_along_dim_alt);
    cudaFree(offsets);
    cudaFree(segment_min);
    cudaFree(segment_max);
    cudaFree(segment_range);
    cudaFree(temp_storage);
}

// template <int N_DIM>
// __host__ void build_tree_old(
//     cudaStream_t stream,
//     const float* points, // (N, d)
//     uint32_t* indices, // (N,) output buffer
//     int8_t* split_dims, // (N,) output buffer
//     size_t n_points
// ) {
//     size_t n_levels = floored_log2(n_points) + 1;
//     size_t n_threads = n_points;
//     size_t threads_per_block = 256;
//     size_t n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;

//     // allocate temporary memory for nodes
//     uint32_t* nodes;
//     cudaMalloc(&nodes, n_points * sizeof(uint32_t));

//     // initialize indices and nodes
//     arange_kernel<uint32_t><<<n_blocks, threads_per_block, 0, stream>>>(indices, n_points);
//     fill_kernel<uint32_t><<<n_blocks, threads_per_block, 0, stream>>>(nodes, 0, 0, n_points);
//     fill_kernel<int8_t><<<n_blocks, threads_per_block, 0, stream>>>(split_dims, -1, 0, n_points);

//     // initialize comparator
//     compare_indices<N_DIM> compare{points, split_dims, nodes};
//     compare_indices_test<N_DIM> compare_test{points, split_dims, nodes};

//     // build tree level by level
//     for (size_t level = 0; level < n_levels; ++level) {

//         // sort just by nodes
//         thrust::sort(
//             thrust::cuda::par.on(stream),
//             indices,
//             indices + n_points,
//             compare_test
//         );

//         // find optimal split dimension
//         compute_split_dims_kernel<N_DIM><<<n_blocks, threads_per_block, 0, stream>>>(
//             points,
//             indices,
//             split_dims,
//             level,
//             n_levels,
//             n_points
//         );
        
//         // sort primarily by nodes, secondarily by value along split dimension
//         thrust::sort(
//             thrust::cuda::par.on(stream),
//             indices,
//             indices + n_points,
//             compare
//         );

//         // update nodes
//         update_nodes_kernel<<<n_blocks, threads_per_block, 0, stream>>>(
//             indices,
//             nodes,
//             level,
//             n_levels,
//             n_points
//         );
//     }

//     // free nodes, this should now just be arange(N)
//     cudaFree(nodes);

//     // set split_dims for leaf nodes to -1
//     // fill_kernel<int8_t><<<n_blocks, threads_per_block, 0, stream>>>(split_dims, -1, n_points / 2, n_points);
// }


// __forceinline__ __device__ uint32_t subtree_start(
//     uint32_t node,
//     size_t level,
//     size_t n_levels,
//     size_t n_points
// ) {
//     size_t height = n_levels - level - 1;
//     size_t n_left = node - tree_size(level);
//     size_t start = 
//         tree_size(level) + // nodes above
//         n_left * tree_size(height) + // left internal nodes
//         min(n_left * (size_t(1) << height), n_points - tree_size(n_levels - 1)); // left leaf nodes
//     return start;
// }

// __forceinline__ __device__ size_t subtree_size(
//     uint32_t node,
//     size_t level,
//     size_t n_levels,
//     size_t n_points
// ) {
//     size_t height = n_levels - level - 1;
//     size_t start = ~((~node) << height); // descends 2i+1 to find start of subtree
//     size_t size =
//         tree_size(height) + // internal nodes
//         min(size_t(1) << height, n_points >= start ? n_points - start : 0); // leaf nodes
//     return size;
// }


// __global__ void update_nodes_kernel(
//     const uint32_t* indices, // (N,)
//     uint32_t* nodes, // (N,)
//     size_t level,
//     size_t n_levels,
//     size_t n_points
// ) {
//     size_t idx = threadIdx.x + blockIdx.x * blockDim.x;
//     if ((idx >= n_points) || (idx < tree_size(level))) return;
//     uint32_t node = nodes[indices[idx]];

//     // split around pivot
//     uint32_t left_child = 2 * node + 1;
//     uint32_t right_child = 2 * node + 2;
//     size_t pivot_position = 
//         subtree_start(node, level, n_levels, n_points) +
//         subtree_size(left_child, level + 1, n_levels, n_points);
//     if (idx < pivot_position) {
//         nodes[indices[idx]] = left_child;  // put as left child
//     } else if (idx > pivot_position) {
//         nodes[indices[idx]] = right_child;  // put as right child
//     }
// }

// template <int N_DIM>
// struct compare_indices {
//     const float* points;
//     const int8_t* split_dims;
//     const uint32_t* nodes;

//     __device__ bool operator()(uint32_t i, uint32_t j) const {
//         uint32_t n_i = nodes[i];
//         uint32_t n_j = nodes[j];
//         if (n_i != n_j) {
//             return n_i < n_j; // sort by node first
//         }
//         return points[i * N_DIM + split_dims[n_i]] < points[j * N_DIM + split_dims[n_j]]; // then by value along split dimension
//     }
// };