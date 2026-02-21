#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(err) \
  do { \
    if ((err) != cudaSuccess) { \
      fprintf(stderr, "CUDA错误: %s 行号: %d 信息: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      exit(EXIT_FAILURE); \
    } \
  } while (0)

// 故意耗时：空转一会儿
__global__ void busy_wait(uint64_t cycles) {
  uint64_t start = clock64();
  while ((clock64() - start) < cycles) {}
}

int main() {
  cudaStream_t s;
  CHECK_CUDA(cudaStreamCreate(&s));

  printf("[CPU] 准备 enqueue 一个很慢的 kernel...\n");
  busy_wait<<<1, 1, 0, s>>>((uint64_t)6e9);
  CHECK_CUDA(cudaGetLastError());

  printf("[CPU] kernel 已入队（enqueue）！注意：GPU 可能还在跑。\n");
  printf("[CPU] 现在开始 cudaStreamSynchronize，CPU 会在这里等待...\n");

  CHECK_CUDA(cudaStreamSynchronize(s));

  printf("[CPU] 同步结束：说明这条 stream 的任务都做完了。\n");

  CHECK_CUDA(cudaStreamDestroy(s));
  return 0;
}