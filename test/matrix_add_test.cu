#include <iostream>
#include <chrono>
#include <random>
#include <cmath>
#include <omp.h>
#include "../src/math/matrix_add.cuh"

using namespace std;
using namespace CudaFire;

void cpuMatrixAdd(const f32* A, const f32* B, f32* C, i32 rows, i32 cols) {
    #pragma omp parallel for collapse(2)
    for (i32 i = 0; i < rows; i++) {
        for (i32 j = 0; j < cols; j++) {
            i32 idx = i * cols + j;
            C[idx] = A[idx] + B[idx];
        }
    }
}

void initMatrix(f32* mat, i32 rows, i32 cols) {
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<f32> dis(0.0f, 100.0f);
    
    for (i32 i = 0; i < rows * cols; i++) {
        mat[i] = dis(gen);
    }
}

bool verifyResult(const f32* C_cuda, const f32* C_cpu, i32 size) {
    f32 epsilon = 1e-5f;
    for (i32 i = 0; i < size; i++) {
        if (fabsf(C_cuda[i] - C_cpu[i]) > epsilon) {
            cout << "验证失败: 位置 " << i << " CUDA=" << C_cuda[i] << " CPU=" << C_cpu[i] << endl;
            return false;
        }
    }
    return true;
}

int main() {
    i32 rows = 2048;
    i32 cols = 2048;
    i32 size = rows * cols;
    
    cout << "=====================================" << endl;
    cout << "矩阵加法性能对比测试" << endl;
    cout << "矩阵大小: " << rows << " x " << cols << " (" << size << " 个元素)" << endl;
    cout << "=====================================" << endl << endl;
    
    f32 *h_A = new f32[size];
    f32 *h_B = new f32[size];
    f32 *h_C_cuda = new f32[size];
    f32 *h_C_cpu = new f32[size];
    
    initMatrix(h_A, rows, cols);
    initMatrix(h_B, rows, cols);
    
    f32 *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size * sizeof(f32));
    cudaMalloc(&d_B, size * sizeof(f32));
    cudaMalloc(&d_C, size * sizeof(f32));
    
    cudaMemcpy(d_A, h_A, size * sizeof(f32), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size * sizeof(f32), cudaMemcpyHostToDevice);
    
    auto start = chrono::high_resolution_clock::now();
    matrixAdd(d_A, d_B, d_C, rows, cols);
    cudaDeviceSynchronize();
    auto end = chrono::high_resolution_clock::now();
    auto cuda_time = chrono::duration_cast<chrono::microseconds>(end - start).count();
    
    cudaMemcpy(h_C_cuda, d_C, size * sizeof(f32), cudaMemcpyDeviceToHost);
    
    start = chrono::high_resolution_clock::now();
    cpuMatrixAdd(h_A, h_B, h_C_cpu, rows, cols);
    end = chrono::high_resolution_clock::now();
    auto cpu_time = chrono::duration_cast<chrono::microseconds>(end - start).count();
    
    bool success = verifyResult(h_C_cuda, h_C_cpu, size);
    
    cout << "=====================================" << endl;
    cout << "性能对比结果:" << endl;
    cout << "CUDA GPU 时间: " << cuda_time << " μs" << endl;
    cout << "CPU OpenMP 时间: " << cpu_time << " μs" << endl;
    cout << "加速比: " << (f32)cpu_time / cuda_time << "x" << endl;
    cout << "验证结果: " << (success ? "✅ 通过" : "❌ 失败") << endl;
    cout << "=====================================" << endl;
    
    delete[] h_A;
    delete[] h_B;
    delete[] h_C_cuda;
    delete[] h_C_cpu;
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    return success ? 0 : 1;
}
