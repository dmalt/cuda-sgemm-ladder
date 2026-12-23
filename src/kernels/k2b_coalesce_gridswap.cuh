#pragma once
#include <cuda_runtime.h>

__global__ void k2b_coalesce_gridswap(int M, int N, int K, float alpha,
                                              const float *A, const float *B,
                                              float beta, float *C) {
  // Dispatch order is the same as for sgemm_coalesce_dmalt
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
