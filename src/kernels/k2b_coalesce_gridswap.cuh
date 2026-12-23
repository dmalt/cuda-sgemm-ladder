#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

__global__ void k2b_coalesce_gridswap(int M, int N, int K, float alpha,
                                      const float *A, const float *B,
                                      float beta, float *C) {
  // Dispatch order is the same as for k2_coalesce
  const uint cCol = blockIdx.y * blockDim.x + threadIdx.x;
  const uint cRow = blockIdx.x * blockDim.y + threadIdx.y;

  if (cRow < M && cCol < N) {
    float acc = 0.0;
    for (int i = 0; i < K; i++) {
      acc += A[cRow * K + i] * B[i * N + cCol];
    }
    C[cRow * N + cCol] = alpha * acc + beta * C[cRow * N + cCol];
  }
}

void run_k2b(int M, int N, int K, float alpha, float *A, float *B, float beta,
             float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32, 32);
  k2b_coalesce_gridswap<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
