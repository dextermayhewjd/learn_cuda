#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CHECK_CUDA_ERROR(err) \
    do { \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA错误: %s 行号: %d 信息: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CHECK_CUBLAS_ERROR(err) \
    do { \
        if (err != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS错误: %s 行号: %d 错误码: %d\n", __FILE__, __LINE__, err); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// 故意拖延 stream0：让“乱序读取”更稳定出现
__global__ void busy_wait_kernel(uint64_t cycles) {
    uint64_t start = clock64();
    while ((clock64() - start) < cycles) {}
}

static inline void gemm_col_major_f32(
    cublasHandle_t handle,
    int m, int n, int k,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    float alpha, float beta) {
    CHECK_CUBLAS_ERROR(cublasSgemm(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        m, n, k,
        &alpha,
        A, lda,
        B, ldb,
        &beta,
        C, ldc
    ));
}

int main() {
    cudaStream_t s0, s1; // 创建两条独立的GPU生产线s0、s1
    CHECK_CUDA_ERROR(cudaStreamCreate(&s0));
    CHECK_CUDA_ERROR(cudaStreamCreate(&s1));

    cublasHandle_t h0;
    CHECK_CUBLAS_ERROR(cublasCreate(&h0)); // 创建cuBLAS的“遥控器”h0
    CHECK_CUBLAS_ERROR(cublasSetStream(h0, s0));  // 绑定h0到s0：h0发的矩阵乘法指令只走s0生产线

    int N = 512;
    int m = N, n = N, k = N;
    size_t bytes = (size_t)N * (size_t)N * sizeof(float);

    // pinned host：让 D2H memcpyAsync 不会偷偷同步设备
    // 分配pinned内存（固定内存）：CPU和GPU之间拷贝更快，且不会隐式同步
    float* h_first;
    CHECK_CUDA_ERROR(cudaMallocHost(&h_first, sizeof(float))); // 存最终读取的dC[0]值
    *h_first = -1.0f; 

    // host A/B pinned
    float *hA, *hB; // 存矩阵A、B的CPU数据（全设为1.0）
    CHECK_CUDA_ERROR(cudaMallocHost(&hA, bytes)); 
    CHECK_CUDA_ERROR(cudaMallocHost(&hB, bytes));
    for (size_t i = 0; i < (size_t)N * (size_t)N; ++i) { hA[i] = 1.0f; hB[i] = 1.0f; }

    // GPU侧分配内存dA、dB、dC：存矩阵A、B、C的GPU数据
    float *dA, *dB, *dC;
    CHECK_CUDA_ERROR(cudaMalloc(&dA, bytes));
    CHECK_CUDA_ERROR(cudaMalloc(&dB, bytes));
    CHECK_CUDA_ERROR(cudaMalloc(&dC, bytes));

    // stream0：入队 H2D + 清零 C
    // 第一步：s0先把CPU的hA、hB拷贝到GPU的dA、dB，再把dC清零（值为0）
    CHECK_CUDA_ERROR(cudaMemcpyAsync(dA, hA, bytes, cudaMemcpyHostToDevice, s0));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(dB, hB, bytes, cudaMemcpyHostToDevice, s0));
    CHECK_CUDA_ERROR(cudaMemsetAsync(dC, 0, bytes, s0));

    // stream0：先拖延，再 GEMM 写 dC
    // 第二步：s0执行“拖延kernel”（空转2e9时钟周期，故意拖慢）
    busy_wait_kernel<<<1, 1, 0, s0>>>((uint64_t)2e9);
    CHECK_CUDA_ERROR(cudaGetLastError());

    
    // 第三步：s0执行矩阵乘法（dC = 1*A*B + 0*C）：因为A、B全是1，dC每个值应该是512
    float alpha = 1.0f, beta = 0.0f;
    gemm_col_major_f32(h0, m, n, k, dA, m, dB, k, dC, m, alpha, beta);

    // // ======================这一段 让其能够正常数值==============================
    
    // // ====================== 关键修改1：创建Event（标记s0完成） ======================
    // cudaEvent_t s0_done;
    // CHECK_CUDA_ERROR(cudaEventCreate(&s0_done));
    // // 把Event记录到s0的队列末尾：s0做完矩阵乘法后，才会标记s0_done为“完成”
    // CHECK_CUDA_ERROR(cudaEventRecord(s0_done, s0));

    // // ====================== 关键修改2：让s1等待s0_done完成 ======================
    // CHECK_CUDA_ERROR(cudaStreamWaitEvent(s1, s0_done, 0));

    // // ======================上面 让其能够正常数值==============================

    // stream1：不等 stream0，直接读 dC[0]
    CHECK_CUDA_ERROR(cudaMemcpyAsync(h_first, dC, sizeof(float), cudaMemcpyDeviceToHost, s1));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(s1));

    printf("[WRONG] cross-stream read without event: h_first = %.1f (常见为 0.0)\n", *h_first);

    // 清理
    CHECK_CUBLAS_ERROR(cublasDestroy(h0));
    CHECK_CUDA_ERROR(cudaFree(dA));
    CHECK_CUDA_ERROR(cudaFree(dB));
    CHECK_CUDA_ERROR(cudaFree(dC));

    CHECK_CUDA_ERROR(cudaFreeHost(hA));
    CHECK_CUDA_ERROR(cudaFreeHost(hB));
    CHECK_CUDA_ERROR(cudaFreeHost(h_first));

    CHECK_CUDA_ERROR(cudaStreamDestroy(s0));
    CHECK_CUDA_ERROR(cudaStreamDestroy(s1));
    return 0;
}