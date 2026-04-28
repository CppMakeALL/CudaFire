#pragma once

#include "../common/type.cuh"
#include "../common/error.cuh"

namespace CudaFire {

void matrixAdd(const f32* A, const f32* B, f32* C, i32 rows, i32 cols);

}
