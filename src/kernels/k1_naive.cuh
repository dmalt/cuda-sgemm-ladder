#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

__global__ void k1_naive(int M, int N, int K, float alpha, const float *A,
                         const float *B, float beta, float *C) {
  const uint x = blockIdx.x * blockDim.x + threadIdx.x; // row number
  const uint y = blockIdx.y * blockDim.y + threadIdx.y; // col number

  if (x < M && y < N) {
    float acc = 0.0;
    for (int i = 0; i < K; i++) {
      acc += A[x * K + i] * B[i * N + y];
    }
    C[x * N + y] = alpha * acc + beta * C[x * N + y];
  }
}

void run_k1(int M, int N, int K, float alpha, float *A, float *B,
                  float beta, float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32, 32);
  k1_naive<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
