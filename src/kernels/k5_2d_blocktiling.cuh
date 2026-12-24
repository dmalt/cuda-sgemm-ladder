#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

template <const uint BM, const uint BN, const uint BK, const uint TM,
          const uint TN>
__global__ void k5_2d_blocktiling(int M, int N, int K, float alpha,
                                        const float *A, const float *B,
                                        float beta, float *C) {
  constexpr uint nThreads = (BM * BN) / (TM * TN);

  static_assert(BM % TM == 0, "thread tiles must fill the block tile");
  static_assert(BN % TN == 0, "thread tiles must fill the block tile");
  static_assert(nThreads % BK == 0, "each pass must load whole rows of A");
  static_assert(nThreads % BN == 0, "each pass must load whole rows of B");
  static_assert(BM % (nThreads / BK) == 0, "A loads must split evenly");
  static_assert(BK % (nThreads / BN) == 0, "B loads must split evenly");

  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  float threadResults[TM * TN] = {0.0};
  float regTM[TM] = {0.0};
  float regTN[TN] = {0.0};

  const uint k = BN / TN;

  const uint strideA = nThreads / BK;
  const uint strideB = nThreads / BN;

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint tCol = threadIdx.x % k;
  const uint tRow = threadIdx.x / k;

  const uint loadColA = threadIdx.x % BK;
  const uint loadRowA = threadIdx.x / BK;
  const uint loadColB = threadIdx.x % BN;
  const uint loadRowB = threadIdx.x / BN;

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    for (int loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
      As[(loadRowA + loadOffset) * BK + loadColA] =
          A[(loadRowA + loadOffset) * K + loadColA];
    }
    for (int loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
      Bs[(loadRowB + loadOffset) * BN + loadColB] =
          B[(loadRowB + loadOffset) * N + loadColB];
    }

    __syncthreads();
    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      for (int iTM = 0; iTM < TM; ++iTM) {
        regTM[iTM] = As[(iTM + tRow * TM) * BK + iDot];
      }
      for (int iTN = 0; iTN < TN; ++iTN) {
        regTN[iTN] = Bs[iDot * BN + iTN + tCol * TN];
      }

      for (int iTM = 0; iTM < TM; ++iTM) {
        for (int iTN = 0; iTN < TN; ++iTN) {
          threadResults[iTM * TN + iTN] += regTM[iTM] * regTN[iTN];
        }
      }
    }

    __syncthreads();
  }
  uint index;
  for (int iTM = 0; iTM < TM; ++iTM) {
    for (int iTN = 0; iTN < TN; ++iTN) {
      index = (tRow * TM + iTM) * N + tCol * TN + iTN;
      C[index] = alpha * threadResults[iTM * TN + iTN] + beta * C[index];
    }
  }
}


void run_k5(int M, int N, int K, float alpha, float *A, float *B, float beta,
            float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  const uint BM = 128;
  const uint BN = 128;
  dim3 gridDim(ceil_div(N, BN), ceil_div(M, BM));
  dim3 blockDim((BM * BN) / (TM * TN));
  k5_2d_blocktiling<BM, BN, BK, TM, TN>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
