#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

template <const uint BM, const uint BN, const uint BK, const uint TM>
__global__ void k4_1d_blocktiling(int M, int N, int K, float alpha,
                                  const float *A, const float *B, float beta,
                                  float *C) {
  static_assert(BM == BK * TM, "threads must fill Bs in one load");
  static_assert(BN == BK * TM, "threads must fill As in one load");

  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  float threadResults[TM] = {0.0};

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint tCol = threadIdx.x % BN;
  const uint tRow = threadIdx.x / BN;

  const uint loadColA = threadIdx.x % BK;
  const uint loadRowA = threadIdx.x / BK;
  const uint loadColB = threadIdx.x % BN;
  const uint loadRowB = threadIdx.x / BN;

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    As[loadRowA * BK + loadColA] = A[loadRowA * K + loadColA];
    Bs[loadRowB * BN + loadColB] = B[loadRowB * N + loadColB];

    __syncthreads();
    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      float b = Bs[iDot * BN + tCol];
      for (int iRes = 0; iRes < TM; ++iRes) {
        threadResults[iRes] += As[(tRow * TM + iRes) * BK + iDot] * b;
      }
    }

    __syncthreads();
  }

  for (int iRes = 0; iRes < TM; ++iRes) {
    C[(tRow * TM + iRes) * N + tCol] =
        alpha * threadResults[iRes] + beta * C[(tRow * TM + iRes) * N + tCol];
  }
}

void run_k4(int M, int N, int K, float alpha, float *A,
                                float *B, float beta, float *C) {
  const uint BM = 64;
  const uint BN = 64;
  const uint BK = 8;
  const uint TM = 8;
  dim3 gridDim(ceil_div(N, BN), ceil_div(M, BM));
  dim3 blockDim((BM * BN) / TM);
  k4_1d_blocktiling<BM, BN, BK, TM>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
