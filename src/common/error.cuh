#pragma once
#include <stdio.h>
#include <cuda_runtime.h>

namespace CudaFire {
    #define CHECK_CUDA(err) \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA Error: %s (line %d)\n", cudaGetErrorString(err), __LINE__); \
            exit(1); \
        }
}