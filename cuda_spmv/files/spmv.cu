//ONLY MODIFY THIS FILE
#include "spmv.h"
#include "gpuerrors.h"
#include "gputimer.h"
#include <cstdio>
#include <cstdlib>

// ─────────────────────────────────────────────
// KERNEL 1: Warp-per-row with shared vector cache
// For m <= 10 (n <= 1024)
// 1024 threads/block → 32 warps → 32 rows/block
// Fermi-compatible (no warp shuffles)
// ─────────────────────────────────────────────
__global__ void spmv_warp_per_row(const float* __restrict__ matrix,
                                   const float* __restrict__ vector,
                                   float* __restrict__ result,
                                   int n) {
    // shared[0..n-1]              = vector cache
    // shared[n..n+blockDim.x-1]  = warp reduction scratch
    extern __shared__ float shared[];

    int tid           = threadIdx.x;
    int lane          = tid & 31;
    int warpId        = tid >> 5;
    int warpsPerBlock = blockDim.x >> 5;
    int row           = blockIdx.x * warpsPerBlock + warpId;

    // Cache vector cooperatively
    for (int i = tid; i < n; i += blockDim.x)
        shared[i] = vector[i];
    __syncthreads();

    float sum = 0.0f;
    if (row < n) {
        const float* row_ptr = matrix + (size_t)row * n;
        int col = lane;
        // Unroll by 4 to hide memory latency
        for (; col + 3*32 < n; col += 4*32) {
            sum += row_ptr[col]    * shared[col];
            sum += row_ptr[col+32] * shared[col+32];
            sum += row_ptr[col+64] * shared[col+64];
            sum += row_ptr[col+96] * shared[col+96];
        }
        for (; col < n; col += 32)
            sum += row_ptr[col] * shared[col];
    }

    // Store to reduction scratch
    float* red = shared + n;
    red[tid] = sum;
    __syncthreads();

    // Lane 0 of each warp reduces its 32 values
    if (lane == 0 && row < n) {
        float total = 0.0f;
        float* base = red + warpId * 32;
        #pragma unroll
        for (int i = 0; i < 32; i++)
            total += base[i];
        result[row] = total;
    }
}

// ─────────────────────────────────────────────
// KERNEL 2: Block-per-row with shared vector cache
// For m == 11 (n = 2048)
// Vector is 8KB, fits well in 48KB smem
// ─────────────────────────────────────────────
#define BPR_THREADS 256

__global__ void spmv_block_per_row(const float* __restrict__ matrix,
                                    const float* __restrict__ vector,
                                    float* __restrict__ result,
                                    int n) {
    // shared[0..n-1]                 = vector cache
    // shared[n..n+BPR_THREADS-1]     = reduction scratch
    extern __shared__ float shared[];

    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Cache vector cooperatively
    for (int i = tid; i < n; i += BPR_THREADS)
        shared[i] = vector[i];
    __syncthreads();

    float sum = 0.0f;
    const float* row_ptr = matrix + (size_t)row * n;

    int col = tid;
    for (; col + 3*BPR_THREADS < n; col += 4*BPR_THREADS) {
        sum += row_ptr[col]               * shared[col];
        sum += row_ptr[col+BPR_THREADS]   * shared[col+BPR_THREADS];
        sum += row_ptr[col+2*BPR_THREADS] * shared[col+2*BPR_THREADS];
        sum += row_ptr[col+3*BPR_THREADS] * shared[col+3*BPR_THREADS];
    }
    for (; col < n; col += BPR_THREADS)
        sum += row_ptr[col] * shared[col];

    // Tree reduction
    float* partial = shared + n;
    partial[tid] = sum;
    __syncthreads();

    for (int stride = BPR_THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride)
            partial[tid] += partial[tid + stride];
        __syncthreads();
    }

    if (tid == 0)
        result[row] = partial[0];
}

// ─────────────────────────────────────────────
// KERNEL 3: Block-per-row WITHOUT shared vector cache
// For m == 12 (n = 4096)
// 4096 blocks × 16KB smem would thrash; rely on L2 instead
// Only reduction scratch (1KB) in shared mem → higher occupancy
// ─────────────────────────────────────────────
__global__ void spmv_block_per_row_large(const float* __restrict__ matrix,
                                          const float* __restrict__ vector,
                                          float* __restrict__ result,
                                          int n) {
    __shared__ float partial[BPR_THREADS];

    int row = blockIdx.x;
    int tid = threadIdx.x;

    float sum = 0.0f;
    const float* row_ptr = matrix + (size_t)row * n;

    int col = tid;
    for (; col + 3*BPR_THREADS < n; col += 4*BPR_THREADS) {
        sum += row_ptr[col]               * vector[col];
        sum += row_ptr[col+BPR_THREADS]   * vector[col+BPR_THREADS];
        sum += row_ptr[col+2*BPR_THREADS] * vector[col+2*BPR_THREADS];
        sum += row_ptr[col+3*BPR_THREADS] * vector[col+3*BPR_THREADS];
    }
    for (; col < n; col += BPR_THREADS)
        sum += row_ptr[col] * vector[col];

    partial[tid] = sum;
    __syncthreads();

    for (int stride = BPR_THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride)
            partial[tid] += partial[tid + stride];
        __syncthreads();
    }

    if (tid == 0)
        result[row] = partial[0];
}

// ─────────────────────────────────────────────
// HOST FUNCTION
// ─────────────────────────────────────────────
void gpuKernel(const float* const matrix, const float* const vector,
               float* result, const int m, const int n, double* gpu_kernel_time) {

    float *d_matrix, *d_vector, *d_result;

    size_t mat_bytes = (size_t)n * n * sizeof(float);
    size_t vec_bytes = (size_t)n * sizeof(float);

    HANDLE_ERROR(cudaMalloc(&d_matrix, mat_bytes));
    HANDLE_ERROR(cudaMalloc(&d_vector, vec_bytes));
    HANDLE_ERROR(cudaMalloc(&d_result, vec_bytes));

    HANDLE_ERROR(cudaMemcpy(d_matrix, matrix, mat_bytes, cudaMemcpyHostToDevice));
    HANDLE_ERROR(cudaMemcpy(d_vector, vector, vec_bytes, cudaMemcpyHostToDevice));

    GpuTimer timer;
    timer.Start();

    if (m <= 10) {
        // n <= 1024: warp-per-row, 32 warps/block = 32 rows/block
        // smem: n floats (vector cache) + 1024 floats (reduction scratch)
        const int TPB         = 1024;
        const int warpsPerBlk = TPB / 32;
        int blocks            = (n + warpsPerBlk - 1) / warpsPerBlk;
        size_t smem           = (size_t)(n + TPB) * sizeof(float);
        spmv_warp_per_row<<<blocks, TPB, smem>>>(d_matrix, d_vector, d_result, n);

    } else if (m == 11) {
        // n = 2048: block-per-row WITH shared vector cache
        // smem: 2048 + 256 = 2304 floats = 9KB → ~5 blocks/SM, good occupancy
        size_t smem = (size_t)(n + BPR_THREADS) * sizeof(float);
        spmv_block_per_row<<<n, BPR_THREADS, smem>>>(d_matrix, d_vector, d_result, n);

    } else {
        // m == 12, n = 4096: block-per-row WITHOUT shared vector cache
        // smem: only 256 floats = 1KB → maximum occupancy, L2 caches vector
        spmv_block_per_row_large<<<n, BPR_THREADS>>>(d_matrix, d_vector, d_result, n);
    }

    HANDLE_ERROR(cudaGetLastError());
    HANDLE_ERROR(cudaDeviceSynchronize());

    timer.Stop();
    *gpu_kernel_time = timer.Elapsed();

    HANDLE_ERROR(cudaMemcpy(result, d_result, vec_bytes, cudaMemcpyDeviceToHost));

    HANDLE_ERROR(cudaFree(d_matrix));
    HANDLE_ERROR(cudaFree(d_vector));
    HANDLE_ERROR(cudaFree(d_result));
}


