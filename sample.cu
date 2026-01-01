#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#ifndef TILE_DIM
#define TILE_DIM 16
#endif

// Simple tiled transpose using shared memory.
// - A is width x height in row-major
// - B is height x width in row-major
__global__ void transposeShared(const float* __restrict__ A,
                                float* __restrict__ B,
                                int width, int height)
{
    __shared__ float tile[TILE_DIM][TILE_DIM];

    // Global coordinates for reading A
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // Breakpoint #1: inspect x,y, thread/block, and A index
    if (x < width && y < height) {
        tile[threadIdx.y][threadIdx.x] = A[y * width + x];
    }
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        asm("brkpt;"); // or just place a breakpoint on the next line in VS Code
    }

    __syncthreads(); // Breakpoint #2: step over sync and observe tile contents

    // Global coordinates for writing B (transposed)
    int tx = blockIdx.y * TILE_DIM + threadIdx.x;
    int ty = blockIdx.x * TILE_DIM + threadIdx.y;

    if (tx < height && ty < width) {
        B[ty * height + tx] = tile[threadIdx.x][threadIdx.y];
    }
}

static void checkCuda(cudaError_t e, const char* msg)
{
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

int main()
{
    const int width  = 64;
    const int height = 48;
    const size_t bytesA = (size_t)width * height * sizeof(float);
    const size_t bytesB = (size_t)height * width * sizeof(float);

    float* hA = (float*)std::malloc(bytesA);
    float* hB = (float*)std::malloc(bytesB);

    // Fill A with a recognizable pattern
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            hA[y * width + x] = (float)(y * 1000 + x);

    float *dA = nullptr, *dB = nullptr;
    checkCuda(cudaMalloc(&dA, bytesA), "cudaMalloc dA");
    checkCuda(cudaMalloc(&dB, bytesB), "cudaMalloc dB");
    checkCuda(cudaMemcpy(dA, hA, bytesA, cudaMemcpyHostToDevice), "H2D A");

    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((width + TILE_DIM - 1) / TILE_DIM,
              (height + TILE_DIM - 1) / TILE_DIM);

    transposeShared<<<grid, block>>>(dA, dB, width, height);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    checkCuda(cudaMemcpy(hB, dB, bytesB, cudaMemcpyDeviceToHost), "D2H B");

    // Quick correctness spot-check: B[x,y] should equal A[y,x]
    // In linear indexing: B has shape (width x height) in row-major with leading dimension height.
    int sx = 3, sy = 5;
    float a = hA[sy * width + sx];
    float b = hB[sx * height + sy];
    std::printf("Check: A[%d,%d]=%.1f  B[%d,%d]=%.1f\n", sy, sx, a, sx, sy, b);

    cudaFree(dA);
    cudaFree(dB);
    std::free(hA);
    std::free(hB);
    return 0;
}
