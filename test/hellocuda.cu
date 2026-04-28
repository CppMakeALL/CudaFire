#include <stdio.h>

// CUDA 核函数：在显卡上运行
__global__ void helloCUDA() {
    printf("✅ Hello from CUDA GPU! 线程编号: %d\n", threadIdx.x);
}

int main() {
    // 1. 输出CPU信息
    printf("👉 运行在 CPU 上\n");
    
    // 2. 调用 CUDA 核函数
    // <<<1, 5>>> 表示：1个块，每个块5个线程
    helloCUDA<<<1, 5>>>();
    
    // 等待GPU执行完成
    cudaDeviceSynchronize();
    
    // 3. 输出显卡信息
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("\n=====================================\n");
    printf("🖥️  显卡名称: %s\n", prop.name);
    printf("🚀 计算能力: %d.%d\n", prop.major, prop.minor);
    printf("✅ CUDA 运行成功！\n");
    
    return 0;
}