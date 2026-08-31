//Do NOT MODIFY THIS FILE
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include "device_launch_parameters.h"
#include "gputimer.h"
#include "gpuerrors.h"
#include "spmv.h"


// Function prototypes
void fill_sparse_matrix_random(float* matrix, int size, int* num_nonzeros, 
                               float* values, int* col_indices, int* row_ptr, float sparsity);
void fill_vector_random(float* vector, int size);
double compute_mse(const float* result1, const float* result2, int size);
void cpu_spmv_dense(const float* matrix, const float* vector, float* result, int n);	

int main(int argc, char** argv) {
    srand(time(NULL));

    // Parse parameters
    int m = 5;
    int n = 32;
    float sparsity = 0.7f;

    if (argc > 1) {
        m = atoi(argv[1]);
        n = (1 << m);
    }
    if (argc > 2) {
        sparsity = atof(argv[2]);
        if (sparsity < 0.0f || sparsity > 1.0f) sparsity = 0.7f;
    }

    // Allocate memory
    float* matrix = (float*)malloc(n * n * sizeof(float));
    float* vector = (float*)malloc(n * sizeof(float));
    float* result_cpu = (float*)malloc(n * sizeof(float));
    float* result_gpu = (float*)malloc(n * sizeof(float));

    HANDLE_NULL(matrix);
    HANDLE_NULL(vector);
    HANDLE_NULL(result_cpu);
    HANDLE_NULL(result_gpu);

    int num_nonzeros = 0;
    int* row_ptr = (int*)malloc((n + 1) * sizeof(int));
    int* col_indices = (int*)malloc(n * n * sizeof(int));
    float* values = (float*)malloc(n * n * sizeof(float));

    // Generate random data
    fill_sparse_matrix_random(matrix, n, &num_nonzeros, values, col_indices, row_ptr, sparsity);
    fill_vector_random(vector, n);

    // CPU computation
    cpu_spmv_dense(matrix, vector, result_cpu, n);

    // GPU computation
    double gpu_kernel_time = 0.0;
    clock_t gpu_start = clock();
    gpuKernel(matrix, vector, result_gpu, m, n, &gpu_kernel_time);
    clock_t gpu_end = clock();
    double gpu_total_time = 1000.0 * (gpu_end - gpu_start) / CLOCKS_PER_SEC;

    double mse = compute_mse(result_cpu, result_gpu, n);

    printf("\nm=%d n=%d nnz=%d GPU=%g ms GPU-Kernel=%g ms mse=%g\n\n",
           m, n, num_nonzeros, gpu_total_time, gpu_kernel_time, mse);

    free(matrix);
    free(vector);
    free(result_cpu);
    free(result_gpu);
    free(row_ptr);
    free(col_indices);
    free(values);

    return 0;
}

void fill_sparse_matrix_random(float* matrix, int size, int* num_nonzeros,
                               float* values, int* col_indices, int* row_ptr, float sparsity) {
    memset(matrix, 0, size * size * sizeof(float));
    *num_nonzeros = 0;
    row_ptr[0] = 0;

    for (int row = 0; row < size; row++) {
        int nnz_in_row = 0;

        for (int col = 0; col < size; col++) {
            float value = 0.0f;
            float random_prob = (float)rand() / RAND_MAX;

            if (random_prob > sparsity) {
                value = ((float)rand() / RAND_MAX) * 20.0f - 10.0f;
                if (fabs(value) < 0.1f) {
                    value = (value < 0) ? -1.0f : 1.0f;
                }
            }

            if (value != 0.0f) {
                matrix[row * size + col] = value;
                nnz_in_row++;
            }
        }

        *num_nonzeros += nnz_in_row;
        row_ptr[row + 1] = *num_nonzeros;
    }
}

void fill_vector_random(float* vector, int size) {
    for (int i = 0; i < size; i++) {
        vector[i] = ((float)rand() / RAND_MAX) * 10.0f - 5.0f;
    }
}

double compute_mse(const float* result1, const float* result2, int size) {
    double mse = 0.0;
    for (int i = 0; i < size; i++) {
        double diff = result1[i] - result2[i];
        mse += diff * diff;
    }
    return mse / size;
}

void cpu_spmv_dense(const float* matrix, const float* vector, float* result, int n) {
    for (int row = 0; row < n; row++) {
        float sum = 0.0f;
        for (int col = 0; col < n; col++) {
            sum += matrix[row * n + col] * vector[col];
        }
        result[row] = sum;
    }
}

//Do NOT MODIFY THIS FILE