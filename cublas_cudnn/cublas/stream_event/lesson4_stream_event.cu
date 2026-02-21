#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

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

// -------------------------- 0) 一个“故意耗时”的kernel：用来制造乱序更明显 --------------------------
// 作用：在 stream0 里先 spin 一会儿，让 stream1 更容易“先跑到读取那里”
__global__ void busy_wait_kernel(uint64_t clock_cycles) {
    uint64_t start = clock64();
    while ((clock64() - start) < clock_cycles) {
        // 空转
    }
}

// -------------------------- 1) 一个最小 GEMM 封装（column-major 原生） --------------------------
// 为了 Lesson4 聚焦 stream/event，这里用 column-major 的 cublasSgemm 直通。
// A: m×k, B: k×n, C: m×n (都按 column-major 存)
static inline void gemm_col_major_f32(
    cublasHandle_t handle,
    int m, int n, int k,
    const float* d_A, int lda,
    const float* d_B, int ldb,
    float* d_C, int ldc,
    float alpha, float beta
) {
    CHECK_CUBLAS_ERROR(cublasSgemm(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        m, n, k,
        &alpha,
        d_A, lda,
        d_B, ldb,
        &beta,
        d_C, ldc
    ));
}

// -------------------------- 2) main：两条 stream 的并行 + 跨 stream 依赖必须用 event --------------------------
int main() {
    // -------------------------- 2.1 创建两条 stream --------------------------
    cudaStream_t s0, s1;
    CHECK_CUDA_ERROR(cudaStreamCreate(&s0));
    CHECK_CUDA_ERROR(cudaStreamCreate(&s1));

    // -------------------------- 2.2 创建两个 cuBLAS handle（建议：每条 stream 一个） --------------------------
    cublasHandle_t h0, h1;
    CHECK_CUBLAS_ERROR(cublasCreate(&h0));
    CHECK_CUBLAS_ERROR(cublasCreate(&h1));

    // 把 handle 绑定到各自 stream：之后所有 GEMM 都会 enqueue 到对应 stream
    CHECK_CUBLAS_ERROR(cublasSetStream(h0, s0));
    CHECK_CUBLAS_ERROR(cublasSetStream(h1, s1));

    // -------------------------- 2.3 准备矩阵（用大一点让时间更明显） --------------------------
    // 这里用方阵 N×N
    int N = 1024;
    int m = N, n = N, k = N;

    size_t bytes = (size_t)N * (size_t)N * sizeof(float);

    // 为了简单：我们用 column-major 存储（初始化方式不重要，这课看 stream/event）
    float *hA = (float*)malloc(bytes);
    float *hB = (float*)malloc(bytes);
    if (!hA || !hB) {
        fprintf(stderr, "Host malloc failed\n");
        return 1;
    }
    for (int i = 0; i < N * N; ++i) {
        hA[i] = 1.0f;
        hB[i] = 1.0f;
    }

    float *dA0, *dB0, *dC0;
    float *dA1, *dB1, *dC1;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&dA0, bytes));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&dB0, bytes));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&dC0, bytes));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&dA1, bytes));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&dB1, bytes));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&dC1, bytes));

    // -------------------------- 2.4 异步拷贝：把数据分别拷到两条 stream 的队列里 --------------------------
    // 注意：cudaMemcpyAsync 也会入队到 stream
    CHECK_CUDA_ERROR(cudaMemcpyAsync(dA0, hA, bytes, cudaMemcpyHostToDevice, s0));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(dB0, hB, bytes, cudaMemcpyHostToDevice, s0));
    CHECK_CUDA_ERROR(cudaMemsetAsync(dC0, 0, bytes, s0));

    CHECK_CUDA_ERROR(cudaMemcpyAsync(dA1, hA, bytes, cudaMemcpyHostToDevice, s1));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(dB1, hB, bytes, cudaMemcpyHostToDevice, s1));
    CHECK_CUDA_ERROR(cudaMemsetAsync(dC1, 0, bytes, s1));

    // -------------------------- 2.5 Part A：两条 stream 并行/重叠（用 event 计时） --------------------------
    cudaEvent_t s0_start, s0_stop, s1_start, s1_stop;
    cudaEvent_t all_start, all_stop, s1_done;

    CHECK_CUDA_ERROR(cudaEventCreate(&s0_start));
    CHECK_CUDA_ERROR(cudaEventCreate(&s0_stop));
    CHECK_CUDA_ERROR(cudaEventCreate(&s1_start));
    CHECK_CUDA_ERROR(cudaEventCreate(&s1_stop));
    CHECK_CUDA_ERROR(cudaEventCreate(&all_start));
    CHECK_CUDA_ERROR(cudaEventCreate(&all_stop));
    CHECK_CUDA_ERROR(cudaEventCreate(&s1_done));

    float alpha = 1.0f;
    float beta  = 0.0f;

    // all_start 记录在 s0（只是为了测 “总耗时” 的一套技巧）
    CHECK_CUDA_ERROR(cudaEventRecord(all_start, s0));

    // 记录各自 stream 的起止时间
    CHECK_CUDA_ERROR(cudaEventRecord(s0_start, s0));
    gemm_col_major_f32(h0, m, n, k, dA0, m, dB0, k, dC0, m, alpha, beta);
    CHECK_CUDA_ERROR(cudaEventRecord(s0_stop, s0));

    CHECK_CUDA_ERROR(cudaEventRecord(s1_start, s1));
    gemm_col_major_f32(h1, m, n, k, dA1, m, dB1, k, dC1, m, alpha, beta);
    CHECK_CUDA_ERROR(cudaEventRecord(s1_stop, s1));
    CHECK_CUDA_ERROR(cudaEventRecord(s1_done, s1)); // 表示 s1 的 GEMM 已经 enqueue 完并在队列尾

    // 为了测“总耗时”：让 s0 等 s1_done，再记录 all_stop
    CHECK_CUDA_ERROR(cudaStreamWaitEvent(s0, s1_done, 0));
    CHECK_CUDA_ERROR(cudaEventRecord(all_stop, s0));

    // 等 all_stop 完成（也就意味着两个 stream 都做完了）
    CHECK_CUDA_ERROR(cudaEventSynchronize(all_stop));

    float t0 = 0.0f, t1 = 0.0f, tall = 0.0f;
    CHECK_CUDA_ERROR(cudaEventElapsedTime(&t0, s0_start, s0_stop));
    CHECK_CUDA_ERROR(cudaEventElapsedTime(&t1, s1_start, s1_stop));
    CHECK_CUDA_ERROR(cudaEventElapsedTime(&tall, all_start, all_stop));

    printf("---- Part A: 两条 stream 的时间（单位 ms）----\n");
    printf("stream0 GEMM: %.3f ms\n", t0);
    printf("stream1 GEMM: %.3f ms\n", t1);
    printf("总耗时(两条并发的整体): %.3f ms\n", tall);
    printf("如果硬件允许并行，通常 tall 会明显小于 (t0 + t1)\n\n");

    // -------------------------- 2.6 Part B：跨 stream 依赖：不加 event 会“乱序/读到旧数据” --------------------------
    // 我们演示：stream0 里先 busy-wait（拖延），然后做 GEMM 写 dC0
    //          stream1 里立刻去 memcpy dC0[0] 到 host
    // 若不加 event，stream1 的 memcpy 可能发生在 GEMM 之前 -> 读到 0（旧值）
    //
    // 注意：为了演示更稳定，我们把 dC0 先置零，再做 busy-wait 拖延。

    // 先清零 dC0（在 s0）
    CHECK_CUDA_ERROR(cudaMemsetAsync(dC0, 0, bytes, s0));

    // 在 s0 里插入一个耗时 kernel，确保 GEMM 更晚发生
    busy_wait_kernel<<<1, 1, 0, s0>>>( (uint64_t)2e9 ); // cycles 数值可按机器调整
    CHECK_CUDA_ERROR(cudaGetLastError());

    // 在 s0 里 enqueue GEMM（写 dC0）
    gemm_col_major_f32(h0, m, n, k, dA0, m, dB0, k, dC0, m, alpha, beta);

    // (1) 错误演示：stream1 不等待 s0，直接去读 dC0[0]
    float h_first_no_wait = -1.0f;
    CHECK_CUDA_ERROR(cudaMemcpyAsync(&h_first_no_wait, dC0, sizeof(float),
                                    cudaMemcpyDeviceToHost, s1));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(s1)); // 只保证这次拷贝完成，但不保证 dC0 已被 s0 写好

    printf("---- Part B-1: 不加 event 的跨 stream 读取 ----\n");
    printf("h_first_no_wait = %.1f （很可能是 0.0，表示读到旧值）\n\n", h_first_no_wait);

    // (2) 正确演示：用 event 串依赖
    // 在 s0 的 GEMM 后记录一个 event：表示“dC0 已经写完”
    cudaEvent_t c0_ready;
    CHECK_CUDA_ERROR(cudaEventCreate(&c0_ready));
    CHECK_CUDA_ERROR(cudaEventRecord(c0_ready, s0));

    // 让 s1 等待这个 event，再去读 dC0[0]
    float h_first_wait = -1.0f;
    CHECK_CUDA_ERROR(cudaStreamWaitEvent(s1, c0_ready, 0));
    CHECK_CUDA_ERROR(cudaMemcpyAsync(&h_first_wait, dC0, sizeof(float),
                                    cudaMemcpyDeviceToHost, s1));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(s1));

    printf("---- Part B-2: 加 event 串依赖的跨 stream 读取 ----\n");
    printf("h_first_wait    = %.1f （应该是非 0.0，说明读到 GEMM 写出的新值）\n\n", h_first_wait);

    // -------------------------- 2.7 清理资源 --------------------------
    CHECK_CUDA_ERROR(cudaEventDestroy(c0_ready));
    CHECK_CUDA_ERROR(cudaEventDestroy(s0_start));
    CHECK_CUDA_ERROR(cudaEventDestroy(s0_stop));
    CHECK_CUDA_ERROR(cudaEventDestroy(s1_start));
    CHECK_CUDA_ERROR(cudaEventDestroy(s1_stop));
    CHECK_CUDA_ERROR(cudaEventDestroy(all_start));
    CHECK_CUDA_ERROR(cudaEventDestroy(all_stop));
    CHECK_CUDA_ERROR(cudaEventDestroy(s1_done));

    CHECK_CUBLAS_ERROR(cublasDestroy(h0));
    CHECK_CUBLAS_ERROR(cublasDestroy(h1));

    CHECK_CUDA_ERROR(cudaFree(dA0));
    CHECK_CUDA_ERROR(cudaFree(dB0));
    CHECK_CUDA_ERROR(cudaFree(dC0));
    CHECK_CUDA_ERROR(cudaFree(dA1));
    CHECK_CUDA_ERROR(cudaFree(dB1));
    CHECK_CUDA_ERROR(cudaFree(dC1));

    CHECK_CUDA_ERROR(cudaStreamDestroy(s0));
    CHECK_CUDA_ERROR(cudaStreamDestroy(s1));

    free(hA);
    free(hB);

    return 0;
}