#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

__global__ void k1_naive(int M, int N, int K, float alpha, const float *A,
                         const float *B, float beta, float *C) {
  const uint tRow = blockIdx.x * blockDim.x + threadIdx.x; // row number
  const uint tCol = blockIdx.y * blockDim.y + threadIdx.y; // col number

  if (tRow < M && tCol < N) {
    float acc = 0.0;
    for (int iDot = 0; iDot < K; iDot++) {
      acc += A[tRow * K + iDot] * B[iDot * N + tCol];
    }
    C[tRow * N + tCol] = alpha * acc + beta * C[tRow * N + tCol];
  }
}

void run_k1(int M, int N, int K, float alpha, float *A, float *B,
                  float beta, float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32, 32);
  k1_naive<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
