# cuBLAS 101：面向深度学习算子的入门教程

> 目标读者：会一点 C/C++/CUDA、想把深度学习里的核心线性代数算子跑在 NVIDIA GPU 上的人。

## 0. cuBLAS 是什么？

`cuBLAS` 是 NVIDIA 提供的 **BLAS（Basic Linear Algebra Subprograms）GPU 实现**。  
深度学习中大量算子（全连接、卷积的 im2col 变体、注意力里的 QK^T/AV、LayerNorm 中的归约与点积等）都可拆成 BLAS 操作，最核心是：

- GEMM：矩阵乘法（General Matrix Multiply）
- GEMV：矩阵向量
- AXPY / DOT / NRM2：向量基础操作
- Batched / Strided Batched GEMM：小矩阵批处理（Transformer 常见）

一句话：**学好 GEMM + 数据布局 + 精度策略 = 会用 cuBLAS 跑大多数 DL 线性代数热点。**

---

## 1. 先建立最小心智模型（101）

### 1.1 GEMM 公式

cuBLAS 的经典 GEMM 接口对应：


$$C = \alpha \cdot op(A) \cdot op(B) + \beta \cdot C$$


其中 `op(X)` 可以是：

- `X`（不转置）
- `X^T`（转置）
- `X^H`（共轭转置）

### 1.2 列主序（非常关键）

BLAS 默认是 **列主序（column-major）**，而很多 C/C++ 代码习惯行主序。  
你有三种常见做法：

1. 自己的数据就按列主序存（最“原生”）。
2. 行主序数据通过交换 `A/B`、转置标志、`m/n/k` 映射来“等价调用”。
3. 使用 cuBLASLt（更灵活的数据布局描述，工程上常用）。

初学阶段建议先掌握方案 1，再学 2。

### 1.3 Handle 与 Stream

- `cublasHandle_t`：cuBLAS 上下文句柄。
- 句柄可绑定 CUDA Stream：`cublasSetStream(handle, stream)`。
- 推理/训练里常见做法：每个执行流维护自己的 handle，避免串行化。

---

## 2. 第一个可运行示例：FP32 GEMM

下面是最小 C++ 示例（省略错误处理宏会更简洁；实际工程建议封装 `CHECK_CUDA/CHECK_CUBLAS`）：

```cpp
#include <stdio.h>
#include <stdlib.h>
// CUDA核心头文件
#include <cuda_runtime.h>
// cuBLAS头文件
#include <cublas_v2.h>
// 检查CUDA运行时错误
#define CHECK_CUDA_ERROR(err) \
    do { \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA错误: %s 行号: %d 信息: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// 检查cuBLAS错误
#define CHECK_CUBLAS_ERROR(err) \
    do { \
        if (err != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS错误: %s 行号: %d 错误码: %d\n", __FILE__, __LINE__, err); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)


int main() {
    // -------------------------- 1. 定义矩阵参数 --------------------------
    // 矩阵维度：A(2×3), B(3×2), C(2×2)
    int m = 2; // A的行数 / C的行数
    int k = 3; // A的列数 / B的行数
    int n = 2; // B的列数 / C的列数

    // -------------------------- 2. 初始化主机(CPU)矩阵 --------------------------
    // 注意：cuBLAS默认使用**列优先存储**（Fortran格式），而C语言是行优先
    // 所以我们定义矩阵时要按列优先来初始化（小白重点：记这个规则即可）
    float h_A[] = {1, 4, 2, 5, 3, 6}; // A矩阵（列优先）：[[1,2,3],[4,5,6]]
    float h_B[] = {7, 10, 8, 11, 9, 12}; // B矩阵（列优先）：[[7,8,9],[10,11,12]]
    float h_C[4] = {0}; // 结果矩阵C（初始化为0）

    // -------------------------- 3. 分配设备(GPU)内存 --------------------------
    float *d_A, *d_B, *d_C;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_A, m*k*sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_B, k*n*sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C, m*n*sizeof(float)));

    // -------------------------- 4. 将CPU数据拷贝到GPU --------------------------
    CHECK_CUDA_ERROR(cudaMemcpy(d_A, h_A, m*k*sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_B, h_B, k*n*sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C, h_C, m*n*sizeof(float), cudaMemcpyHostToDevice));

    // -------------------------- 5. 创建cuBLAS句柄（核心） --------------------------
    // cuBLAS句柄是使用cuBLAS的入口，类似文件句柄，必须先创建
    cublasHandle_t handle;
    CHECK_CUBLAS_ERROR(cublasCreate(&handle));

    // -------------------------- 6. 执行矩阵乘法（cuBLAS核心函数） --------------------------
    // 标量α和β
    float alpha = 1.0f;
    float beta = 0.0f;

    // cublasSgemm：单精度(float)通用矩阵乘法（S=single，d=double，c=complex）
    // 参数说明（小白重点记）：
    // 1. handle：cuBLAS句柄
    // 2. opA：A矩阵的转置模式（CUBLAS_OP_N=不转置，CUBLAS_OP_T=转置）
    // 3. opB：B矩阵的转置模式
    // 4. m：C的行数 / A（不转置）的行数
    // 5. n：C的列数 / B（不转置）的列数
    // 6. k：A的列数 / B的行数
    // 7. &alpha：标量α的地址
    // 8. d_A：GPU上的A矩阵
    // 9. lda：A矩阵的主维度（不转置时=A的行数m）
    // 10. d_B：GPU上的B矩阵
    // 11. ldb：B矩阵的主维度（不转置时=B的行数k）
    // 12. &beta：标量β的地址
    // 13. d_C：GPU上的C矩阵（输出结果）
    // 14. ldc：C矩阵的主维度（=C的行数m）
    CHECK_CUBLAS_ERROR(cublasSgemm(
        handle,
        CUBLAS_OP_N,  // A不转置
        CUBLAS_OP_N,  // B不转置
        m,            // C的行数
        n,            // C的列数
        k,            // A的列数/B的行数
        &alpha,       // α=1
        d_A,          // GPU上的A
        m,            // lda=A的行数
        d_B,          // GPU上的B
        k,            // ldb=B的行数
        &beta,        // β=0
        d_C,          // GPU上的C（结果）
        m             // ldc=C的行数
    ));

    // -------------------------- 7. 将GPU结果拷贝回CPU --------------------------
    CHECK_CUDA_ERROR(cudaMemcpy(h_C, d_C, m*n*sizeof(float), cudaMemcpyDeviceToHost));

    // -------------------------- 8. 打印结果 --------------------------
    printf("矩阵C = A*B 的结果（2×2）：\n");
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            // 列优先转行优先打印（小白：直接用这个格式即可）
            printf("%.1f ", h_C[j*m + i]);
        }
        printf("\n");
    }

    // -------------------------- 9. 释放资源（必做） --------------------------
    // 销毁cuBLAS句柄
    CHECK_CUBLAS_ERROR(cublasDestroy(handle));
    // 释放GPU内存
    CHECK_CUDA_ERROR(cudaFree(d_A));
    CHECK_CUDA_ERROR(cudaFree(d_B));
    CHECK_CUDA_ERROR(cudaFree(d_C));

    return 0;
}
```

编译示例：

```bash
nvcc gemm_demo.cu -lcublas -o gemm_demo
```

---
