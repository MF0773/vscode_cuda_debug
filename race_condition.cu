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

__global__ void raceKernel(int* counter)
{
    // BUG: multiple threads update *counter concurrently
    (*counter)++;
}

int main()
{
    int* dCounter = nullptr;
    CHECK_CUDA(cudaMalloc(&dCounter, sizeof(int)));
    CHECK_CUDA(cudaMemset(dCounter, 0, sizeof(int)));

    const int blocks = 80;
    const int threads = 256;

    raceKernel<<<blocks, threads>>>(dCounter);
    CHECK_CUDA(cudaDeviceSynchronize());

    int hCounter = 0;
    CHECK_CUDA(cudaMemcpy(&hCounter, dCounter, sizeof(int),
                           cudaMemcpyDeviceToHost));

    std::printf("Expected = %d, got = %d\n",
                blocks * threads, hCounter);

    cudaFree(dCounter);
    return 0;
}
