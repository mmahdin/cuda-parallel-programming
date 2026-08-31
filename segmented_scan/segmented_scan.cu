// segmented_scan.cu
// ONLY MODIFY THIS FILE

#include "segmented_scan.h"
#include "gpuerrors.h"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <stdio.h>
#include <stdlib.h>

#define tx threadIdx.x
#define bx blockIdx.x

// ----------------------------------------------------------------------------
// Safety: define a basic gpuErrchk if the course's gpuerrors.h doesn't provide it
#ifndef gpuErrchk
static inline void gpuAssert(cudaError_t code, const char* file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(code), file, line);
        exit((int)code);
    }
}
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
#endif
// ----------------------------------------------------------------------------

#define BLOCK_THREADS 256
#define ITEMS_PER_THREAD 4
#define BLOCK_ITEMS (BLOCK_THREADS * ITEMS_PER_THREAD)

// Segmented combine operator for pairs (val, flag):
//   (a,fa) ⊗ (b,fb) = ( fb ? b : a+b , fa|fb )
__device__ __forceinline__ void seg_combine(float a_val, int a_flag,
                                            float b_val, int b_flag,
                                            float &out_val, int &out_flag) {
    out_flag = a_flag | b_flag;
    out_val  = (b_flag ? b_val : (a_val + b_val));
}

// Kernel 1: local (within-block) inclusive segmented scan + per-block metadata
// Outputs:
//   cd: local scan result (still missing carry from previous blocks/chunks)
//   block_sum[b]: last-segment sum at end of block b (reduction under seg_combine)
//   block_reset[b]: OR of flags in block b (1 if any segment start occurs in block)
__global__ void segmented_blockscan_local(const float* __restrict__ ad,
                                          const int* __restrict__ fd,
                                          float* __restrict__ cd,
                                          float* __restrict__ block_sum,
                                          int* __restrict__ block_reset,
                                          int nChunk) {
    __shared__ float s_val[BLOCK_ITEMS];
    __shared__ int   s_flag[BLOCK_ITEMS];

    const int blockStart = (int)bx * BLOCK_ITEMS;

    // Load up to BLOCK_ITEMS; pad invalid with identity (0,0)
    float orig_val[ITEMS_PER_THREAD];
    int   orig_flag[ITEMS_PER_THREAD];

#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int local = (int)tx + i * BLOCK_THREADS;
        const int idx   = blockStart + local;
        float v = 0.0f;
        int f = 0;
        if (idx < nChunk) {
            v = ad[idx];
            f = fd[idx];
        }
        s_val[local] = v;
        s_flag[local] = f;
        orig_val[i] = v;
        orig_flag[i] = f;
    }
    __syncthreads();

    // ---------------- Blelloch upsweep on (s_val, s_flag) ----------------
    // After upsweep, s_[BLOCK_ITEMS-1] holds reduction of the whole block.
    for (int offset = 1; offset < (int)(BLOCK_ITEMS/2); offset <<= 1) {
        const int step = offset << 1;
        // cover all required indices even with only 256 threads
        for (int idx = ((int)tx + 1) * step - 1; idx < BLOCK_ITEMS; idx += BLOCK_THREADS * step) {
            const int left = idx - offset;

            float outv;
            int outf;
            seg_combine(s_val[left], s_flag[left], s_val[idx], s_flag[idx], outv, outf);

            s_val[idx] = outv;
            s_flag[idx] = outf;
        }
        __syncthreads();
    }

    if (tx == 0) {
        // reduction equals the scan value at the end of the block (last segment sum),
        // and OR of flags in the block.
        block_sum[bx] = s_val[BLOCK_ITEMS - 1];
        block_reset[bx] = s_flag[BLOCK_ITEMS - 1];

        // set identity for downsweep (exclusive scan)
        s_val[BLOCK_ITEMS - 1] = 0.0f;
        s_flag[BLOCK_ITEMS - 1] = 0;
    }
    __syncthreads();

    // ---------------- Blelloch downsweep (exclusive scan) ----------------
    for (int offset = (BLOCK_ITEMS >> 1); offset >= 1; offset >>= 1) {
        const int step = offset << 1;
        for (int idx = ((int)tx + 1) * step - 1; idx < BLOCK_ITEMS; idx += BLOCK_THREADS * step) {
            const int left = idx - offset;

            // swap
            const float t_val = s_val[left];
            const int   t_flag = s_flag[left];
            s_val[left] = s_val[idx];
            s_flag[left] = s_flag[idx];

            // s_[idx] = s_[idx] ⊗ t
            float outv;
            int outf;
            seg_combine(s_val[idx], s_flag[idx], t_val, t_flag, outv, outf);
            s_val[idx] = outv;
            s_flag[idx] = outf;
        }
        __syncthreads();
    }

    // Exclusive -> Inclusive for our items, write output
#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int local = (int)tx + i * BLOCK_THREADS;
        const int idx   = blockStart + local;
        if (idx < nChunk) {
            const float prefix_val = s_val[local];
            // prefix_flag is not needed for inclusive value; op uses right flag
            const int f = orig_flag[i];
            const float v = orig_val[i];
            cd[idx] = (f ? v : (prefix_val + v));
        }
    }
}

// Kernel 2: add carry-in to the *first segment only* of each block.
// carry_in[b] is the prefix sum value at the element immediately before this block starts
// (or initial chunk carry for block 0).
__global__ void segmented_add_carry(const int* __restrict__ fd,
                                    float* __restrict__ cd,
                                    const float* __restrict__ carry_in,
                                    int nChunk) {
    const float carry = carry_in[bx];
    if (carry == 0.0f) return;

    __shared__ int firstHead;

    const int blockStart = (int)bx * BLOCK_ITEMS;
    int validCount = nChunk - blockStart;
    if (validCount > BLOCK_ITEMS) validCount = BLOCK_ITEMS;
    if (validCount <= 0) return;

    if (tx == 0) firstHead = validCount;
    __syncthreads();

    // Find earliest index in block where flag==1 (segment start)
#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int local = (int)tx + i * BLOCK_THREADS;
        const int idx = blockStart + local;
        if (local < validCount && idx < nChunk) {
            if (fd[idx] == 1) {
                atomicMin(&firstHead, local);
            }
        }
    }
    __syncthreads();

    const int fh = firstHead;
    // Add carry to elements strictly before the first head (i.e., first segment continuation)
#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int local = (int)tx + i * BLOCK_THREADS;
        const int idx = blockStart + local;
        if (local < fh && local < validCount && idx < nChunk) {
            cd[idx] += carry;
        }
    }
}

// ----------------------------------------------------------------------------

void gpuKernel(float* a, int* flags, float* c, int n) {
    if (n <= 0) return;

    // Decide a chunk size that fits GPU memory (ad + fd + cd + small block arrays)
    size_t freeMem = 0, totalMem = 0;
    gpuErrchk(cudaMemGetInfo(&freeMem, &totalMem));

    const size_t bytesPerElem = sizeof(float) + sizeof(int) + sizeof(float); // ad + fd + cd
    const double useFrac = 0.80; // keep headroom
    size_t usable = (size_t)((double)freeMem * useFrac);

    size_t maxChunkElems = usable / bytesPerElem;
    if (maxChunkElems < (size_t)BLOCK_ITEMS) maxChunkElems = (size_t)BLOCK_ITEMS;
    if (maxChunkElems > (size_t)n) maxChunkElems = (size_t)n;

    // Round down to a multiple of BLOCK_ITEMS for nicer behavior (except if it would become 0)
    size_t rounded = (maxChunkElems / (size_t)BLOCK_ITEMS) * (size_t)BLOCK_ITEMS;
    if (rounded >= (size_t)BLOCK_ITEMS) maxChunkElems = rounded;
    if (maxChunkElems > (size_t)n) maxChunkElems = (size_t)n;

    const int maxBlocks = (int)((maxChunkElems + (size_t)BLOCK_ITEMS - 1) / (size_t)BLOCK_ITEMS);

    // Device buffers (allocated once, reused per chunk)
    float* ad = NULL;
    int*   fd = NULL;
    float* cd = NULL;

    float* d_block_sum = NULL;
    int*   d_block_reset = NULL;
    float* d_carry_in = NULL;

    gpuErrchk(cudaMalloc((void**)&ad, maxChunkElems * sizeof(float)));
    gpuErrchk(cudaMalloc((void**)&fd, maxChunkElems * sizeof(int)));
    gpuErrchk(cudaMalloc((void**)&cd, maxChunkElems * sizeof(float)));

    gpuErrchk(cudaMalloc((void**)&d_block_sum, maxBlocks * sizeof(float)));
    gpuErrchk(cudaMalloc((void**)&d_block_reset, maxBlocks * sizeof(int)));
    gpuErrchk(cudaMalloc((void**)&d_carry_in, maxBlocks * sizeof(float)));

    // Host temp buffers for per-block metadata
    float* h_block_sum   = (float*)malloc((size_t)maxBlocks * sizeof(float));
    int*   h_block_reset = (int*)malloc((size_t)maxBlocks * sizeof(int));
    float* h_carry_in    = (float*)malloc((size_t)maxBlocks * sizeof(float));

    if (!h_block_sum || !h_block_reset || !h_carry_in) {
        fprintf(stderr, "Host allocation failed\n");
        // cleanup
        if (h_block_sum) free(h_block_sum);
        if (h_block_reset) free(h_block_reset);
        if (h_carry_in) free(h_carry_in);
        cudaFree(ad); cudaFree(fd); cudaFree(cd);
        cudaFree(d_block_sum); cudaFree(d_block_reset); cudaFree(d_carry_in);
        return;
    }

    float carry_prev_chunk = 0.0f; // global scan value at end of previous chunk

    for (int offset = 0; offset < n; ) {
        int chunk = (int)maxChunkElems;
        if (offset + chunk > n) chunk = n - offset;

        const int numBlocks = (chunk + BLOCK_ITEMS - 1) / BLOCK_ITEMS;

        // Copy chunk inputs to device
        gpuErrchk(cudaMemcpy(ad, a + offset, (size_t)chunk * sizeof(float), cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemcpy(fd, flags + offset, (size_t)chunk * sizeof(int), cudaMemcpyHostToDevice));

        // Kernel 1: local segmented scan + block metadata
        segmented_blockscan_local<<<numBlocks, BLOCK_THREADS>>>(ad, fd, cd, d_block_sum, d_block_reset, chunk);
        gpuErrchk(cudaGetLastError());

        // Copy per-block metadata back (small)
        gpuErrchk(cudaMemcpy(h_block_sum, d_block_sum, (size_t)numBlocks * sizeof(float), cudaMemcpyDeviceToHost));
        gpuErrchk(cudaMemcpy(h_block_reset, d_block_reset, (size_t)numBlocks * sizeof(int), cudaMemcpyDeviceToHost));

        // Compute carry_in per block on CPU (fast, tiny data)
        float initialCarry = 0.0f;
        if (offset > 0 && flags[offset] == 0) {
            initialCarry = carry_prev_chunk;
        }

        float carry = initialCarry;
        float last_out = initialCarry;

        for (int b = 0; b < numBlocks; ++b) {
            h_carry_in[b] = (b == 0) ? initialCarry : last_out;

            if (h_block_reset[b]) {
                carry = h_block_sum[b];
            } else {
                carry += h_block_sum[b];
            }
            last_out = carry;
        }
        carry_prev_chunk = last_out;

        // Copy carry_in to device
        gpuErrchk(cudaMemcpy(d_carry_in, h_carry_in, (size_t)numBlocks * sizeof(float), cudaMemcpyHostToDevice));

        // Kernel 2: add carry only to the first segment of each block
        segmented_add_carry<<<numBlocks, BLOCK_THREADS>>>(fd, cd, d_carry_in, chunk);
        gpuErrchk(cudaGetLastError());

        // Copy chunk outputs back to host
        gpuErrchk(cudaMemcpy(c + offset, cd, (size_t)chunk * sizeof(float), cudaMemcpyDeviceToHost));

        offset += chunk;
    }

    // Cleanup
    free(h_block_sum);
    free(h_block_reset);
    free(h_carry_in);

    gpuErrchk(cudaFree(ad));
    gpuErrchk(cudaFree(fd));
    gpuErrchk(cudaFree(cd));
    gpuErrchk(cudaFree(d_block_sum));
    gpuErrchk(cudaFree(d_block_reset));
    gpuErrchk(cudaFree(d_carry_in));
}
