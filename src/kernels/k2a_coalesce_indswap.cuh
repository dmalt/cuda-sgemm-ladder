#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

__global__ void k2a_coalesce_indswap(int M, int N, int K, float alpha,
                                     const float *A, const float *B, float beta,
                                     float *C) {
  // Let's say C is 9 x 9 matrix and the block size is 3x3. cCol and cRow
  // mapping translates into the following dispatch order for the elements of C:
  // 01 02 03 10 11 12 19 20 21
  // 04 05 06 13 14 15 22 23 24
  // 07 08 09 16 17 18 25 26 27
  // 28 29 30 37 38 39 46 47 48
  // 31 32 33 40 41 42 49 50 51
  // 34 35 36 43 44 45 52 53 54
  // 55 56 57 64 65 66 73 74 75
  // 58 59 60 67 68 69 76 77 78
  // 61 62 63 70 71 72 79 80 81
  const uint cCol = blockIdx.x * blockDim.x + threadIdx.x;
  const uint cRow = blockIdx.y * blockDim.y + threadIdx.y;

  if (cRow < M && cCol < N) {
    float acc = 0.0;
    for (int i = 0; i < K; i++) {
      acc += A[cRow * K + i] * B[i * N + cCol];
    }
    C[cRow * N + cCol] = alpha * acc + beta * C[cRow * N + cCol];
  }
}

void run_k2a(int M, int N, int K, float alpha, float *A, float *B, float beta,
             float *C) {
  // N and M are swapped on purpose
  dim3 gridDim(ceil_div(N, 32), ceil_div(M, 32));
  dim3 blockDim(32, 32);
  k2a_coalesce_indswap<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
