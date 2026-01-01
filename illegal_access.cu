#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(call) do {                                  \
    cudaError_t _e = (call);                                   \
    if (_e != cudaSuccess) {                                   \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",          \
                     __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1);                                          \
    }                                                          \
} while (0)

__global__ void buggyWrite(float* data, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // GUARANTEED illegal access
    if (idx == 0) {
        data[n + 1024] = 123.0f;
    }
    __syncthreads();
}

int main()
{
    const int n = 1 << 20; // 1,048,576 floats
    const size_t bytes = (size_t)n * sizeof(float);

    float* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, bytes));
    CHECK_CUDA(cudaMemset(d, 0, bytes));

    const int block = 256;
    const int grid  = (n + block - 1) / block;

    buggyWrite<<<grid, block>>>(d, n);

    // Force error to surface here
    cudaError_t e1 = cudaGetLastError();
    if (e1 != cudaSuccess) {
        std::fprintf(stderr, "Launch error: %s\n", cudaGetErrorString(e1));
        return 1;
    }

    cudaError_t e2 = cudaDeviceSynchronize();
    if (e2 != cudaSuccess) {
        std::fprintf(stderr, "Sync error: %s\n", cudaGetErrorString(e2));
        return 1;
    }

    std::puts("Completed without reported error (unexpected).");
    cudaFree(d);
    return 0;
}
