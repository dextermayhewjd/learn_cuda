cmake_minimum_required(VERSION 3.24)

project(matrix_view LANGUAGES CXX CUDA)

# ===== 基本设置 =====
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 生成 compile_commands.json（给 clangd 用）
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ===== 查找 CUDA Toolkit =====
find_package(CUDAToolkit REQUIRED)

# ===== 可执行文件 =====
add_executable(matrix_view
    matrix_view.cu
)

# ===== 链接 CUDA runtime + cuBLAS =====
target_link_libraries(matrix_view
    PRIVATE
    CUDA::cudart
    CUDA::cublas
)