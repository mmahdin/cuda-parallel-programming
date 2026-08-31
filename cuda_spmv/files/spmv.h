//Do NOT MODIFY THIS FILE

#ifndef SPMV_H
#define SPMV_H


void gpuKernel(const float* const matrix, const float* const vector, 
               float* result, const int m, const int n, double* gpu_kernel_time);

#endif

//Do NOT MODIFY THIS FILE
