//Do NOT MODIFY THIS FILE

#ifndef SEGMENTED_SCAN_H
#define SEGMENTED_SCAN_H

// Global flags array that will be set by main
extern int* g_flags;

void gpuKernel(float* a, int* flags, float* c, int n);

#endif

//Do NOT MODIFY THIS FILE