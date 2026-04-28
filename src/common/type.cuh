#pragma once

namespace CudaFire {
    #define KERNEL_FUNC __global__
    #define DEVICE_FUNC __device__
    #define HOST_FUNC __host__
    using f32 = float;
    using f64 = double;
    using u32 = unsigned int;
    using i32 = int;
}