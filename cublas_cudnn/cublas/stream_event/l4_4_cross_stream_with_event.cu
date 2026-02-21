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
    cudaStream_t s0, s1;
    CHECK_CUDA_ERROR(cudaStreamCreate(&s0));
    CHECK_CUDA_ERROR(cudaStreamCreate(&s1));

    cublasHandle_t h0;
    CHECK_CUBLAS_ERROR(cublasCreate(&h0));
    CHECK_CUBLAS_ERROR(cublasSetStream(h0, s0));

    int N = 512;
    int m = N, n = N, k = N;
    size_t bytes = (size_t)N * (size_t)N * sizeof(float);

    // pinned host：保证 D2H memcpyAsync 不偷偷同步
    float* h_first;
    CHECK_CUDA_ERROR(cudaMallocHost(&h_first, sizeof(float)));
    *h_first = -1.0f;

    float *hA, *hB;
    CHECK_CUDA_ERROR(cudaMallocHost(&hA, bytes));
    CHECK_CUDA_ERROR(cudaMallocHost(&hB, bytes));
    for (size_t i = 0; i < (size_t)N * (size_t)N; ++i) { hA[i] = 1.0f; hB[i] = 1.0f; }

    float *dA, *dB, *dC;
    CHECK_CUDA_ERROR(cudaMalloc(&dA, bytes));
    CHECK_CUDA_ERROR(cudaMalloc(&dB, bytes));
    CHECK_CUDA_ERROR(cudaMalloc(&dC, bytes));

    // stream0：入队 H2D + 清零
    CHECK_CUDA_ERROR(cudaMemcpyAsync(dA, hA, bytes, cudaMemcpyHostToDevice, s0));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(dB, hB, bytes, cudaMemcpyHostToDevice, s0));
    CHECK_CUDA_ERROR(cudaMemsetAsync(dC, 0, bytes, s0));

    // stream0：拖延 + GEMM
    busy_wait_kernel<<<1, 1, 0, s0>>>((uint64_t)2e9);
    CHECK_CUDA_ERROR(cudaGetLastError());

    float alpha = 1.0f, beta = 0.0f;
    gemm_col_major_f32(h0, m, n, k, dA, m, dB, k, dC, m, alpha, beta);

//=======================================================================
    // 关键：在 stream0 里记录 “dC 已经写完” 的事件
    // 1. 创建一个“完工打卡器”（空卡片）
    cudaEvent_t c_ready;
    CHECK_CUDA_ERROR(cudaEventCreate(&c_ready));
    // 2. 把打卡卡放到s0生产线的任务队列末尾
    CHECK_CUDA_ERROR(cudaEventRecord(c_ready, s0));

    // stream1：等待这个事件，再去读 dC[0]
    // 3. 让s1生产线等这张打卡卡被打完
    // cudaStreamWaitEvent最后一个参数的0 = “默认等待规则”；
    CHECK_CUDA_ERROR(cudaStreamWaitEvent(s1, c_ready, 0));

//=======================================================================
    CHECK_CUDA_ERROR(cudaMemcpyAsync(h_first, dC, sizeof(float), cudaMemcpyDeviceToHost, s1));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(s1));

    printf("[OK] cross-stream read WITH event: h_first = %.1f (通常约等于 %d)\n", *h_first, N);

    // 清理
    CHECK_CUDA_ERROR(cudaEventDestroy(c_ready));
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