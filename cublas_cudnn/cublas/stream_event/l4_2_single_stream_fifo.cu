#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(err) \
  do { \
    if ((err) != cudaSuccess) { \
      fprintf(stderr, "CUDA错误: %s 行号: %d 信息: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      exit(EXIT_FAILURE); \
    } \
  } while (0)

__global__ void add_one(float* x) { x[0] += 1.0f; }

int main() {
  cudaStream_t s;
  CHECK_CUDA(cudaStreamCreate(&s));

  float* d = nullptr;
  CHECK_CUDA(cudaMalloc(&d, sizeof(float)));

  // pinned host：保证 memcpyAsync 真异步
  float* h = nullptr;
  CHECK_CUDA(cudaMallocHost((void**)&h, sizeof(float)));
  *h = -1.0f;

  // 同一 stream：严格 FIFO
  CHECK_CUDA(cudaMemsetAsync(d, 0, sizeof(float), s));   // 先置 0
  add_one<<<1,1,0,s>>>(d);                               // 再 +1
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpyAsync(h, d, sizeof(float), cudaMemcpyDeviceToHost, s)); // 最后拷回

  CHECK_CUDA(cudaStreamSynchronize(s)); // 等这条队列全部完成
  printf("h = %.1f（应该稳定为 1.0）\n", *h);

  CHECK_CUDA(cudaFreeHost(h));
  CHECK_CUDA(cudaFree(d));
  CHECK_CUDA(cudaStreamDestroy(s));
  return 0;
}