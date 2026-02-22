/*
nvcc -std=c++17 lesson3_lt_matmul_steps.cu -lcublasLt -lcublas -o lesson3_steps
./lesson3_steps 1
./lesson3_steps 2
./lesson3_steps 3
./lesson3_steps 4
./lesson3_steps 5
./lesson3_steps 6
*/

#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(expr) do {                              \
  cudaError_t _e = (expr);                                 \
  if (_e != cudaSuccess) {                                 \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n",          \
      __FILE__, __LINE__, cudaGetErrorString(_e));          \
    std::exit(1);                                          \
  }                                                        \
} while (0)

#define LT_CHECK(expr) do {                                \
  cublasStatus_t _s = (expr);                              \
  if (_s != CUBLAS_STATUS_SUCCESS) {                       \
    std::fprintf(stderr, "cuBLASLt error %s:%d: %d\n",      \
      __FILE__, __LINE__, (int)_s);                        \
    std::exit(1);                                          \
  }                                                        \
} while (0)

// ---------------- CPU reference ----------------
static void cpu_gemm_rowmajor_f32(int m, int n, int k,
                                  const float* A,
                                  const float* B,
                                  float* C) {
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float acc = 0.f;
      for (int p = 0; p < k; ++p) acc += A[i * k + p] * B[p * n + j];
      C[i * n + j] = acc;
    }
  }
}

static float max_abs_diff(const std::vector<float>& a,
                          const std::vector<float>& b) {
  assert(a.size() == b.size());
  float md = 0.f;
  for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
  return md;
}

// ---------------- Context ----------------
struct Ctx {
  // problem sizes
  int m = 0, n = 0, k = 0;
  int ldA = 0, ldB = 0, ldC = 0, ldD = 0;

  // host buffers
  std::vector<float> hA, hB, hC, hD, hRef;

  // device buffers
  float *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr;

  // lt objects
  cublasLtHandle_t lt = nullptr;
  cudaStream_t stream = nullptr;

  cublasLtMatmulDesc_t opDesc = nullptr;
  cublasLtMatrixLayout_t aLayout = nullptr, bLayout = nullptr, cLayout = nullptr, dLayout = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulHeuristicResult_t heur{};
  int returnedAlgo = 0;
};

// ---------------- Step 1: setup data ----------------
static void Step1_SetupProblem(Ctx& ctx) {
  std::cout << "\n[Step1] Setup problem + data + CPU reference\n";

  // small sizes for debug
  ctx.m = 5; ctx.n = 7; ctx.k = 4;

  // row-major contiguous
  ctx.ldA = ctx.k;
  ctx.ldB = ctx.n;
  ctx.ldC = ctx.n;
  ctx.ldD = ctx.n;

  ctx.hA.resize(ctx.m * ctx.k);
  ctx.hB.resize(ctx.k * ctx.n);
  ctx.hC.assign(ctx.m * ctx.n, 0.f);
  ctx.hD.assign(ctx.m * ctx.n, 0.f);
  ctx.hRef.assign(ctx.m * ctx.n, 0.f);

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  for (auto& x : ctx.hA) x = dist(rng);
  for (auto& x : ctx.hB) x = dist(rng);

  cpu_gemm_rowmajor_f32(ctx.m, ctx.n, ctx.k, ctx.hA.data(), ctx.hB.data(), ctx.hRef.data());

  CUDA_CHECK(cudaMalloc(&ctx.dA, ctx.hA.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&ctx.dB, ctx.hB.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&ctx.dC, ctx.hC.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&ctx.dD, ctx.hD.size() * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(ctx.dA, ctx.hA.data(), ctx.hA.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ctx.dB, ctx.hB.data(), ctx.hB.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ctx.dC, ctx.hC.data(), ctx.hC.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(ctx.dD, 0, ctx.hD.size() * sizeof(float)));

  LT_CHECK(cublasLtCreate(&ctx.lt));
  CUDA_CHECK(cudaStreamCreate(&ctx.stream));

  std::cout << "  m=" << ctx.m << " n=" << ctx.n << " k=" << ctx.k << "\n";
  std::cout << "  ldA=" << ctx.ldA << " ldB=" << ctx.ldB << " ldC=" << ctx.ldC << " ldD=" << ctx.ldD << "\n";
  std::cout << "  OK: device buffers + lt handle + stream created\n";
}

// ---------------- Step 2: create MatmulDesc ----------------
static void Step2_CreateMatmulDesc(Ctx& ctx) {
  std::cout << "\n[Step2] Create MatmulDesc (computeType + trans)\n";

  // FP32 compute, FP32 scale
  LT_CHECK(cublasLtMatmulDescCreate(&ctx.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

  cublasOperation_t transA = CUBLAS_OP_N;
  cublasOperation_t transB = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(ctx.opDesc, CUBLASLT_MATMUL_DESC_TRANSA,
                                         &transA, sizeof(transA)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(ctx.opDesc, CUBLASLT_MATMUL_DESC_TRANSB,
                                         &transB, sizeof(transB)));

  std::cout << "  OK: opDesc created (TRANSA=N, TRANSB=N)\n";
}

// ---------------- Step 3: create MatrixLayouts ----------------
static void Step3_CreateMatrixLayouts(Ctx& ctx) {
  std::cout << "\n[Step3] Create MatrixLayouts (rows/cols/ld/dtype)\n";

  // A:[m,k], B:[k,n], C/D:[m,n]  (all row-major later via ORDER attribute)
  LT_CHECK(cublasLtMatrixLayoutCreate(&ctx.aLayout, CUDA_R_32F, ctx.m, ctx.k, ctx.ldA));
  LT_CHECK(cublasLtMatrixLayoutCreate(&ctx.bLayout, CUDA_R_32F, ctx.k, ctx.n, ctx.ldB));
  LT_CHECK(cublasLtMatrixLayoutCreate(&ctx.cLayout, CUDA_R_32F, ctx.m, ctx.n, ctx.ldC));
  LT_CHECK(cublasLtMatrixLayoutCreate(&ctx.dLayout, CUDA_R_32F, ctx.m, ctx.n, ctx.ldD));

  std::cout << "  OK: a/b/c/d layouts created (dtype=f32)\n";
}

// ---------------- Step 4: set ORDER=ROW ----------------
static void Step4_SetRowMajorOrder(Ctx& ctx) {
  std::cout << "\n[Step4] Set ORDER=ROW (row-major native)\n";

  cublasLtOrder_t row = CUBLASLT_ORDER_ROW;
  LT_CHECK(cublasLtMatrixLayoutSetAttribute(ctx.aLayout, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                           &row, sizeof(row)));
  LT_CHECK(cublasLtMatrixLayoutSetAttribute(ctx.bLayout, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                           &row, sizeof(row)));
  LT_CHECK(cublasLtMatrixLayoutSetAttribute(ctx.cLayout, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                           &row, sizeof(row)));
  LT_CHECK(cublasLtMatrixLayoutSetAttribute(ctx.dLayout, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                           &row, sizeof(row)));

  std::cout << "  OK: ORDER set to ROW for A/B/C/D\n";
}

// ---------------- Step 5: heuristic pick algo (workspace=0) ----------------
static void Step5_PickHeuristicAlgo(Ctx& ctx) {
  std::cout << "\n[Step5] Preference + Heuristic (pick one algo, workspace=0)\n";

  LT_CHECK(cublasLtMatmulPreferenceCreate(&ctx.pref));
  size_t ws = 0;
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(ctx.pref,
                                               CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                               &ws, sizeof(ws)));

  ctx.returnedAlgo = 0;
  LT_CHECK(cublasLtMatmulAlgoGetHeuristic(
      ctx.lt,
      ctx.opDesc,
      ctx.aLayout,
      ctx.bLayout,
      ctx.cLayout,
      ctx.dLayout,
      ctx.pref,
      1,               // request 1 algo
      &ctx.heur,
      &ctx.returnedAlgo));

  if (ctx.returnedAlgo <= 0) {
    std::fprintf(stderr, "  FAIL: no heuristic algo found (ws=0). Next lesson will add workspace.\n");
    std::exit(1);
  }

  std::cout << "  OK: got 1 heuristic algo (ws=0)\n";
}

// ---------------- Step 6: run lt matmul + check ----------------
static void Step6_RunAndCheck(Ctx& ctx) {
  std::cout << "\n[Step6] cublasLtMatmul + sync + compare with CPU reference\n";

  float alpha = 1.f;
  float beta  = 0.f;

  // workspace=0 for minimal
  void* workspace = nullptr;
  size_t workspaceSize = 0;

  LT_CHECK(cublasLtMatmul(
      ctx.lt,
      ctx.opDesc,
      &alpha,
      ctx.dA, ctx.aLayout,
      ctx.dB, ctx.bLayout,
      &beta,
      ctx.dC, ctx.cLayout,     // pass C explicitly (even if beta=0) — compatibility safer
      ctx.dD, ctx.dLayout,
      &ctx.heur.algo,
      workspace, workspaceSize,
      ctx.stream));

  CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

  CUDA_CHECK(cudaMemcpy(ctx.hD.data(), ctx.dD, ctx.hD.size() * sizeof(float), cudaMemcpyDeviceToHost));

  float diff = max_abs_diff(ctx.hD, ctx.hRef);
  std::cout << "  max_abs_diff = " << diff << "\n";
  std::cout << "  OK: if diff ~ 1e-5 or smaller, row-major Lt matmul is correct.\n";
}

// ---------------- Cleanup ----------------
static void Cleanup(Ctx& ctx) {
  if (ctx.pref)   { cublasLtMatmulPreferenceDestroy(ctx.pref); ctx.pref = nullptr; }
  if (ctx.aLayout){ cublasLtMatrixLayoutDestroy(ctx.aLayout); ctx.aLayout = nullptr; }
  if (ctx.bLayout){ cublasLtMatrixLayoutDestroy(ctx.bLayout); ctx.bLayout = nullptr; }
  if (ctx.cLayout){ cublasLtMatrixLayoutDestroy(ctx.cLayout); ctx.cLayout = nullptr; }
  if (ctx.dLayout){ cublasLtMatrixLayoutDestroy(ctx.dLayout); ctx.dLayout = nullptr; }
  if (ctx.opDesc) { cublasLtMatmulDescDestroy(ctx.opDesc); ctx.opDesc = nullptr; }

  if (ctx.stream) { CUDA_CHECK(cudaStreamDestroy(ctx.stream)); ctx.stream = nullptr; }
  if (ctx.lt)     { cublasLtDestroy(ctx.lt); ctx.lt = nullptr; }

  if (ctx.dA) { CUDA_CHECK(cudaFree(ctx.dA)); ctx.dA = nullptr; }
  if (ctx.dB) { CUDA_CHECK(cudaFree(ctx.dB)); ctx.dB = nullptr; }
  if (ctx.dC) { CUDA_CHECK(cudaFree(ctx.dC)); ctx.dC = nullptr; }
  if (ctx.dD) { CUDA_CHECK(cudaFree(ctx.dD)); ctx.dD = nullptr; }
}

int main(int argc, char** argv) {
  int step = 6;
  if (argc >= 2) step = std::atoi(argv[1]);
  step = std::max(1, std::min(6, step));

  std::cout << "Run Lesson3 steps up to: " << step << "\n";

  Ctx ctx;
  try {
    // 你指定跑到第几步，我就顺序执行到第几步（这样依赖关系最清晰）
    if (step >= 1) Step1_SetupProblem(ctx);
    if (step >= 2) Step2_CreateMatmulDesc(ctx);
    if (step >= 3) Step3_CreateMatrixLayouts(ctx);
    if (step >= 4) Step4_SetRowMajorOrder(ctx);
    if (step >= 5) Step5_PickHeuristicAlgo(ctx);
    if (step >= 6) Step6_RunAndCheck(ctx);
  } catch (...) {
    Cleanup(ctx);
    throw;
  }

  Cleanup(ctx);
  return 0;
}