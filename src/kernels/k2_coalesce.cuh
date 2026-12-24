#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

template <const uint BLOCKSIZE>
__global__ void k2_coalesce(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  // Let's say C is 9 x 9 matrix and the block size is 3x3. tCol and tRow
  // mapping translates into the following dispatch order for the elements of C:
  // 01 02 03 28 29 30 55 56 57
  // 04 05 06 31 32 33 58 59 60
  // 07 08 09 34 35 36 61 62 63
  // 10 11 12 37 38 39 64 65 66
  // 13 14 15 40 41 42 67 68 69
  // 16 17 18 43 44 45 70 71 72
  // 19 20 21 46 47 48 73 74 75
  // 22 23 24 49 50 51 76 77 78
  // 25 26 27 52 53 54 79 80 81
  const uint tRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
  const uint tCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

  if (tRow < M && tCol < N) {
    float acc = 0.0;
    for (int iDot = 0; iDot < K; iDot++) {
      acc += A[tRow * K + iDot] * B[iDot * N + tCol];
    }
    C[tRow * N + tCol] = alpha * acc + beta * C[tRow * N + tCol];
  }
}

void run_k2(int M, int N, int K, float alpha, float *A, float *B, float beta,
            float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32 * 32);
  k2_coalesce<32><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
