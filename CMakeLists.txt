cmake_minimum_required(VERSION 3.16)
project(CudaFire)

enable_language(CUDA)

# 创建矩阵加法库
add_library(matrix_add_lib STATIC
    src/math/matrix_add.cu
)

target_include_directories(matrix_add_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

set_target_properties(matrix_add_lib PROPERTIES
    CUDA_ARCHITECTURES 86
)

# Hello CUDA 测试程序
add_executable(hello test/hellocuda.cu)
set_target_properties(hello PROPERTIES
    CUDA_ARCHITECTURES 86 
)

# 矩阵加法测试程序
add_executable(matrix_add_test test/matrix_add_test.cu)
target_link_libraries(matrix_add_test matrix_add_lib)
set_target_properties(matrix_add_test PROPERTIES
    CUDA_ARCHITECTURES 86
)

# Cuda架构
# 86：RTX 30 系列
# 89：RTX 40 系列