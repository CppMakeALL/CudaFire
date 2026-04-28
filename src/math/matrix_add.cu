#include "matrix_add.cuh"

namespace CudaFire {

KERNEL_FUNC void matrixAddKernel(const f32* A, const f32* B, f32* C, i32 rows, i32 cols) {
    i32 row = blockIdx.y * blockDim.y + threadIdx.y;
    i32 col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < rows && col < cols) {
        i32 idx = row * cols + col;
        C[idx] = A[idx] + B[idx];
    }
}

void matrixAdd(const f32* A, const f32* B, f32* C, i32 rows, i32 cols) {
    dim3 blockSize(16, 16);
    dim3 gridSize((cols + blockSize.x - 1) / blockSize.x, (rows + blockSize.y - 1) / blockSize.y);
    
    matrixAddKernel<<<gridSize, blockSize>>>(A, B, C, rows, cols);
    CHECK_CUDA(cudaGetLastError());
}

}
