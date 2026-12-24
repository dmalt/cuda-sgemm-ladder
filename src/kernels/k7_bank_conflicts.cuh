#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

template <const uint BM, const uint BN, const uint BK, const uint TM,
          const uint TN>
__global__ void k7_bank_conflicts(int M, int N, int K, float alpha, float *A,
                                  float *B, float beta, float *C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  float threadResults[TM * TN] = {0.0};
  float regTM[TM] = {0.0};
  float regTN[TN] = {0.0};

  const uint k = BN / TN;

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint tCol = threadIdx.x % k;
  const uint tRow = threadIdx.x / k;

  const uint loadColA = threadIdx.x % (BK / 4);
  const uint loadRowA = threadIdx.x / (BK / 4);
  const uint loadColB = threadIdx.x % (BN / 4);
  const uint loadRowB = threadIdx.x / (BN / 4);

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    float4 tmp = reinterpret_cast<float4 *>(&A[loadRowA * K + loadColA * 4])[0];
    As[(loadColA * 4 + 0) * BM + loadRowA] = tmp.x;
    As[(loadColA * 4 + 1) * BM + loadRowA] = tmp.y;
    As[(loadColA * 4 + 2) * BM + loadRowA] = tmp.z;
    As[(loadColA * 4 + 3) * BM + loadRowA] = tmp.w;

    const uint c4 = loadColB * 4;
    tmp = reinterpret_cast<float4 *>(&B[loadRowB * N + c4])[0];
    Bs[loadRowB * BN + ((c4 + 0) % TN) * k + (c4 + 0) / TN] = tmp.x;
    Bs[loadRowB * BN + ((c4 + 1) % TN) * k + (c4 + 1) / TN] = tmp.y;
    Bs[loadRowB * BN + ((c4 + 2) % TN) * k + (c4 + 2) / TN] = tmp.z;
    Bs[loadRowB * BN + ((c4 + 3) % TN) * k + (c4 + 3) / TN] = tmp.w;
    __syncthreads();

    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      for (int iTM = 0; iTM < TM; ++iTM) {
        regTM[iTM] = As[iDot * BM + tRow * TM + iTM];
      }
      for (int iTN = 0; iTN < TN; ++iTN) {
        regTN[iTN] = Bs[iDot * BN + iTN * k + tCol];
      }

      for (int iTM = 0; iTM < TM; ++iTM) {
        for (int iTN = 0; iTN < TN; ++iTN) {
          threadResults[iTM * TN + iTN] += regTM[iTM] * regTN[iTN];
        }
      }
    }

    __syncthreads();
  }
  for (int iTM = 0; iTM < TM; iTM += 1) {
    for (int iTN = 0; iTN < TN; iTN += 4) {
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(tRow * TM + iTM) * N + tCol * TN + iTN])[0];
      tmp.x = alpha * threadResults[iTM * TN + iTN + 0] + beta * tmp.x;
      tmp.y = alpha * threadResults[iTM * TN + iTN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[iTM * TN + iTN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[iTM * TN + iTN + 3] + beta * tmp.w;
      reinterpret_cast<float4 *>(
          &C[(tRow * TM + iTM) * N + tCol * TN + iTN])[0] = tmp;
    }
  }
}

void run_k7(int M, int N, int K, float alpha, float *A, float *B, float beta,
            float *C) {
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  if (M >= 128 and N >= 128) {
    const uint BM = 128;
    const uint BN = 128;
    dim3 gridDim(ceil_div(N, BN), ceil_div(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    k7_bank_conflicts<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    // this is a hacky solution to the underlying problem
    // of not having proper bounds checking in the kernel
    const uint BM = 64;
    const uint BN = 64;
    dim3 gridDim(ceil_div(N, BN), ceil_div(M, BM));
    dim3 blockDim((BM * BN) / (TM * TN));
    k7_bank_conflicts<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}
