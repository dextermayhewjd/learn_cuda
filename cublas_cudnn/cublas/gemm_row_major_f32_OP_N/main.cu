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

/*
 * -------------------------- 核心：Row-major GEMM（不搬数据） --------------------------
 *
 * 目标：输入 A/B/C 都是 row-major
 *      C = alpha * A * B + beta * C
 *
 * 但 cuBLAS 的 cublasSgemm 默认是 column-major。
 *
 * 关键等价：
 *   RowMajor(A) 这块内存，从 cuBLAS 角度（ColMajor）看，等价于 A^T
 *   所以：
 *     C = A*B   (row-major)
 *   转置：
 *     C^T = (A*B)^T = B^T * A^T
 *
 * 于是我们让 cuBLAS 去算 column-major 的：
 *     C_cm = B_cm * A_cm
 * 其中：
 *   B_cm 指向 B_rm 的内存（被解释为 B^T）
 *   A_cm 指向 A_rm 的内存（被解释为 A^T）
 *   C_cm 写到 C_rm 的内存（被解释为 C^T）
 *
 * 这样最后在 CPU 端按 row-major 读 C_rm，就得到了 C。
 */
void gemm_row_major_f32(
    cublasHandle_t handle,
    int m, int n, int k,
    const float* d_A, int lda_rm,  // A: m×k row-major，紧凑时 lda_rm=k
    const float* d_B, int ldb_rm,  // B: k×n row-major，紧凑时 ldb_rm=n
    float* d_C, int ldc_rm,        // C: m×n row-major，紧凑时 ldc_rm=n
    float alpha, float beta
) {
    // 这里调用 cublasSgemm 的维度要“对调”
    // 因为我们算的是 C^T (n×m) = B^T (n×k) * A^T (k×m)
    //
    // cublasSgemm 的参数是 column-major 语义：
    //   C (M×N) = A (M×K) * B (K×N)
    //
    // 所以设置：
    //   M = n, N = m, K = k
    //   A 指针传 d_B（表示 B^T）
    //   B 指针传 d_A（表示 A^T）
    //
    // leading dimension（主维度）：
    //   对于 column-major 的矩阵，ld = “行数”
    //   B^T 的行数是 n  => lda = ldb_rm（紧凑时就是 n）
    //   A^T 的行数是 k  => ldb = lda_rm（紧凑时就是 k）
    //   C^T 的行数是 n  => ldc = ldc_rm（紧凑时就是 n）
    CHECK_CUBLAS_ERROR(cublasSgemm(
        handle,
        CUBLAS_OP_N,  // A 不转置（因为内存视角已经是 B^T）
        CUBLAS_OP_N,  // B 不转置（因为内存视角已经是 A^T）
        n,            // M = n  (C^T 的行数)
        m,            // N = m  (C^T 的列数)
        k,            // K = k
        &alpha,       // alpha
        d_B,          // A = B_rm（被当成 B^T）
        ldb_rm,       // lda = n（紧凑时）
        d_A,          // B = A_rm（被当成 A^T）
        lda_rm,       // ldb = k（紧凑时）
        &beta,        // beta
        d_C,          // C = C_rm（被写成 C^T）
        ldc_rm        // ldc = n（紧凑时）
    ));
}

int main() {
    // -------------------------- 1. 定义矩阵参数 --------------------------
    // 我们要算：C = A * B
    // A: (m×k), B: (k×n), C: (m×n)
    int m = 2; // A的行数 / C的行数
    int k = 3; // A的列数 / B的行数
    int n = 2; // B的列数 / C的列数

    // -------------------------- 2. 初始化主机(CPU)矩阵（Row-major） --------------------------
    // 注意：这次我们用“行优先”填数据（C语言习惯）
    // A(2×3) = [[1,2,3],
    //           [4,5,6]]
    float h_A[] = {
        1, 2, 3,
        4, 5, 6
    };

    // B(3×2) = [[7, 8],
    //           [9,10],
    //           [11,12]]
    float h_B[] = {
        7,  8,
        9, 10,
        11,12
    };

    // C(2×2) 初始化为 0
    float h_C[4] = {0};

    // Row-major 的 leading dimension（紧凑矩阵时）
    int lda_rm = k; // A 每行有 k 个元素
    int ldb_rm = n; // B 每行有 n 个元素
    int ldc_rm = n; // C 每行有 n 个元素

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
    cublasHandle_t handle;
    CHECK_CUBLAS_ERROR(cublasCreate(&handle));

    // -------------------------- 6. 执行矩阵乘法（Row-major 版本） --------------------------
    float alpha = 1.0f;
    float beta  = 0.0f;

    // 这一步非常关键：我们调用的是 gemm_row_major_f32
    // 你输入的是 row-major A/B/C，但内部会自动映射到 cuBLAS 的 column-major 调用。
    gemm_row_major_f32(
        handle,
        m, n, k,
        d_A, lda_rm,
        d_B, ldb_rm,
        d_C, ldc_rm,
        alpha, beta
    );

    // -------------------------- 7. 将GPU结果拷贝回CPU --------------------------
    CHECK_CUDA_ERROR(cudaMemcpy(h_C, d_C, m*n*sizeof(float), cudaMemcpyDeviceToHost));

    // -------------------------- 8. 打印结果（Row-major 直接打印） --------------------------
    printf("矩阵C = A*B 的结果（%d×%d，Row-major）：\n", m, n);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            // Row-major 索引：C[i][j] = h_C[i*ldc + j]
            printf("%.1f ", h_C[i*ldc_rm + j]);
        }
        printf("\n");
    }

    // -------------------------- 9. 释放资源（必做） --------------------------
    CHECK_CUBLAS_ERROR(cublasDestroy(handle));
    CHECK_CUDA_ERROR(cudaFree(d_A));
    CHECK_CUDA_ERROR(cudaFree(d_B));
    CHECK_CUDA_ERROR(cudaFree(d_C));

    return 0;
}