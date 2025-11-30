//ONLY MODIFY THIS FILE!
//YOU CAN MODIFY EVERYTHING IN THIS FILE!

#include "bmm.h"

#define tx threadIdx.x
#define ty threadIdx.y
#define tz threadIdx.z

#define bx blockIdx.x
#define by blockIdx.y
#define bz blockIdx.z

// TILEX and TILEY are used to set the number of threads in a CUDA block 
#define TILEX 32
#define TILEY 16

// Tile dimension for shared memory - use the maximum of TILEX and TILEY
// to ensure we can load square tiles
#if TILEY > TILEX
	#define TILE_DIM TILEY
#else
	#define TILE_DIM TILEX
#endif

dim3 getDimGrid(const int m, const int n) {
	// Calculate number of blocks needed in each dimension
	// Each block computes a TILEX x TILEY tile of the output
	dim3 dimGrid((n + TILEX - 1) / TILEX, (n + TILEY - 1) / TILEY);
	return dimGrid;
}

dim3 getDimBlock(const int m, const int n) {
	// Each block has TILEX x TILEY threads
	dim3 dimBlock(TILEX, TILEY);
	return dimBlock;
}

__global__ void kernelFunc(float* ad, float* bd, float* cd, const int m, const int n) {
	// Shared memory for tiles of A and B
	__shared__ float As[TILEY][TILE_DIM];
	__shared__ float Bs[TILE_DIM][TILEX];
	
	// Calculate global row and column for this thread
	int row = by * TILEY + ty;
	int col = bx * TILEX + tx;
	
	// Accumulator for the dot product
	float sum = 0.0f;
	
	// Loop over tiles
	int numTiles = (n + TILE_DIM - 1) / TILE_DIM;
	
	for (int t = 0; t < numTiles; t++) {
		// Load tile of A into shared memory
		// Each thread loads one element
		int aCol = t * TILE_DIM + tx;
		if (row < n && aCol < n) {
			As[ty][tx] = mem2d(ad, m, row, aCol);
		} else {
			As[ty][tx] = 0.0f;
		}
		
		// Load tile of B into shared memory
		int bRow = t * TILE_DIM + ty;
		if (bRow < n && col < n) {
			Bs[ty][tx] = mem2d(bd, m, bRow, col);
		} else {
			Bs[ty][tx] = 0.0f;
		}
		
		// Synchronize to ensure all data is loaded
		__syncthreads();
		
		// Compute partial dot product for this tile
		#pragma unroll
		for (int k = 0; k < TILE_DIM; k++) {
			sum += As[ty][k] * Bs[k][tx];
		}
		
		// Synchronize before loading next tile
		__syncthreads();
	}
	
	// Write result to global memory
	if (row < n && col < n) {
		mem2d(cd, m, row, col) = sum;
	}
}