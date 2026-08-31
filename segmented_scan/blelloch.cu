// blelloch_scan.cu
#include <cuda_runtime.h>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 512
#endif

// این کرنل: برای هر بلوک، روی 2*BLOCK_SIZE عنصر scan انجام می‌دهد.
// خروجی: exclusive scan
__global__ void blelloch_exclusive_scan_block(const float* __restrict__ d_in,
                                              float* __restrict__ d_out,
                                              int n)
{
    // shared memory برای 2*BLOCK_SIZE عنصر
    __shared__ float s_data[2 * BLOCK_SIZE];

    int tid = threadIdx.x;
    int blockStart = 2 * BLOCK_SIZE * blockIdx.x;

    // هر ترد دو عنصر را بارگذاری می‌کند (اگر خارج از n بود، 0 می‌گذارد)
    int i0 = blockStart + tid;
    int i1 = blockStart + tid + BLOCK_SIZE;

    s_data[tid] = (i0 < n) ? d_in[i0] : 0.0f;
    s_data[tid + BLOCK_SIZE] = (i1 < n) ? d_in[i1] : 0.0f;

    __syncthreads();

    // -------------------------
    // 1) Up-sweep (Reduce)
    // -------------------------
    // در اینجا d اندازه "نیمه" است و هر مرحله دو برابر می‌شود:
    // d = 1, 2, 4, ... , BLOCK_SIZE
    // stride = 2*d
    for (int d = 1; d <= BLOCK_SIZE; d <<= 1)
    {
        int stride = d << 1;  // 2*d

        // هر ترد مسئول یکی از نودهای سطح جاری است:
        // idx = (tid+1)*stride - 1
        int idx = (tid + 1) * stride - 1;

        if (idx < 2 * BLOCK_SIZE)
        {
            // جمع نیمه چپ به انتهای بازه
            // s[idx] += s[idx - d]
            s_data[idx] += s_data[idx - d];
        }

        __syncthreads();
    }

    // حالا s_data[2*BLOCK_SIZE - 1] جمع کل است.
    // برای ساخت exclusive scan باید ریشه را 0 کنیم.
    if (tid == 0)
        s_data[2 * BLOCK_SIZE - 1] = 0.0f;

    __syncthreads();

    // -------------------------
    // 2) Down-sweep
    // -------------------------
    // حالا d را نصف‌نصف کم می‌کنیم:
    // d = BLOCK_SIZE, BLOCK_SIZE/2, ... , 1
    for (int d = BLOCK_SIZE; d >= 1; d >>= 1)
    {
        int stride = d << 1;
        int idx = (tid + 1) * stride - 1;

        if (idx < 2 * BLOCK_SIZE)
        {
            // swap + accumulate
            float t = s_data[idx - d];
            s_data[idx - d] = s_data[idx];
            s_data[idx] += t;
        }

        __syncthreads();
    }

    // حالا s_data شامل exclusive scan است.

    // نوشتن خروجی به global (با رعایت n)
    if (i0 < n) d_out[i0] = s_data[tid];
    if (i1 < n) d_out[i1] = s_data[tid + BLOCK_SIZE];
}
