
#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

template <const uint BM, const uint BN, const uint BK, const uint WM,
          const uint WN, const uint LM, const uint LN,
          const uint MIN_BLOCKS = 1>
__global__ void __launch_bounds__((BM * BN) / ((WM / LM) * (WN / LN)),
                                  MIN_BLOCKS)
    k8_warptiling(int M, int N, int K, float alpha, float *A, float *B,
                  float beta, float *C) {
  constexpr uint WLS = 4; // wide load stride
  constexpr uint TM = WM / LM;
  constexpr uint TN = WN / LN;
  constexpr uint nThreads = (BM * BN) / (TM * TN);

  static_assert(LM * LN == 32, "lane tile must be exactly 32 elements (warp)");
  static_assert(WM % LM == 0, "lane tiles must fill the warp tile along M");
  static_assert(WN % (LN * WLS) == 0, "lanes must get whole float4s along N");
  static_assert(BN % WN == 0, "warp tiles must fill the block tile");
  static_assert(BM % WM == 0, "warp tiles must fill the block tile");
  static_assert(BM == BN, "A and B are loaded in the same loop");
  static_assert(BK % WLS == 0, "A is loaded as float4");
  static_assert((BM * BK) % (nThreads * WLS) == 0, "loads must split evenly");
  static_assert(nThreads % (BK / WLS) == 0, "each pass must load whole rows");
  static_assert(nThreads % (BN / WLS) == 0, "each pass must load whole rows");

  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  float threadResults[TM * TN] = {0.0};
  float regTM[TM] = {0.0};
  float regTN[TN] = {0.0};

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint iWarp = threadIdx.x / 32;
  // warp grid is BN / WN x BM / WM
  const uint wN = BN / WN; // number of warp tiles in a block tile along N
  const uint wCol = iWarp % wN;
  const uint wRow = iWarp / wN;

  const uint iLane = threadIdx.x % 32;
  const uint lRow = iLane / LN;
  const uint lCol = iLane % LN;

  constexpr uint ltN =
      WN / WLS / LN; // num of lane tiles in a warp tile along N

  const uint loadColA = threadIdx.x % (BK / WLS);
  const uint loadRowA = threadIdx.x / (BK / WLS);
  const uint loadColB = threadIdx.x % (BN / WLS);
  const uint loadRowB = threadIdx.x / (BN / WLS);

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  // float4 loads per thread to fill As (same count for Bs, since BM == BN)
  constexpr uint nLoads = (BM * BK) / (nThreads * WLS);
  constexpr uint rowStrideA = BM / nLoads; // A rows covered by one threads pass
  constexpr uint rowStrideB = BK / nLoads; // B rows covered by one threads pass

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    for (int iLoad = 0; iLoad != nLoads; ++iLoad) {
      const uint rowA = loadRowA + iLoad * rowStrideA;
      float4 tmp = reinterpret_cast<float4 *>(&A[rowA * K + loadColA * WLS])[0];
      As[(loadColA * WLS + 0) * BM + rowA] = tmp.x;
      As[(loadColA * WLS + 1) * BM + rowA] = tmp.y;
      As[(loadColA * WLS + 2) * BM + rowA] = tmp.z;
      As[(loadColA * WLS + 3) * BM + rowA] = tmp.w;

      const uint rowB = loadRowB + iLoad * rowStrideB;
      reinterpret_cast<float4 *>(&Bs[rowB * BN + loadColB * WLS])[0] =
          reinterpret_cast<float4 *>(&B[rowB * N + loadColB * WLS])[0];
    }
    __syncthreads();
    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      for (int iTM = 0; iTM < TM; ++iTM) {
        regTM[iTM] = As[iDot * BM + wRow * WM + lRow * TM + iTM];
      }
      for (int ltCol = 0; ltCol < ltN; ++ltCol) { // lane tile column
        for (int i = 0; i < WLS; ++i) {
          regTN[ltCol * WLS + i] =
              Bs[iDot * BN + wCol * WN + ltCol * WLS * LN + lCol * WLS + i];
        }
      }
      for (int iTM = 0; iTM < TM; ++iTM) {
        for (int iTN = 0; iTN < TN; ++iTN) {
          threadResults[iTM * TN + iTN] += regTM[iTM] * regTN[iTN];
        }
      }
    }
    __syncthreads();
  }
  for (int ltCol = 0; ltCol < ltN; ++ltCol) { // lane tile column
    uint c = wCol * WN + ltCol * WLS * LN + lCol * WLS;
    for (int iTM = 0; iTM < TM; iTM += 1) {
      uint r = wRow * WM + lRow * TM + iTM;
      float4 tmp = reinterpret_cast<float4 *>(&C[r * N + c])[0];
      tmp.x = alpha * threadResults[iTM * TN + ltCol * WLS + 0] + beta * tmp.x;
      tmp.y = alpha * threadResults[iTM * TN + ltCol * WLS + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[iTM * TN + ltCol * WLS + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[iTM * TN + ltCol * WLS + 3] + beta * tmp.w;
      reinterpret_cast<float4 *>(&C[r * N + c])[0] = tmp;
    }
  }
}

void run_k8(int M, int N, int K, float alpha, float *A, float *B, float beta,
            float *C) {
  const uint BK = 8;
  const uint LM = 8;
  const uint LN = 4;
  const uint BM = 128;
  const uint BN = 128;
  constexpr uint WM = 64;
  constexpr uint WN = 32;
  dim3 gridDim(ceil_div(N, BN), ceil_div(M, BM));
  dim3 blockDim((BM * BN) / ((WM / LM) * (WN / LN)));
  k8_warptiling<BM, BN, BK, WM, WN, LM, LN>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void run_k8a(int M, int N, int K, float alpha, float *A, float *B, float beta,
             float *C) {
  const uint BK = 16;
  const uint LM = 8;
  const uint LN = 4;
  const uint BM = 128;
  const uint BN = 128;
  constexpr uint WM = 64;
  constexpr uint WN = 32;
  dim3 gridDim(ceil_div(N, BN), ceil_div(M, BM));
  dim3 blockDim((BM * BN) / ((WM / LM) * (WN / LN)));
  k8_warptiling<BM, BN, BK, WM, WN, LM, LN>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void run_k8b(int M, int N, int K, float alpha, float *A, float *B, float beta,
             float *C) {
  const uint BK = 16;
  // lane tile is one subtile of a warptile. It's how the lanes of one
  // warp are organized for the fixed 'when' indices
  const uint LM = 8;
  const uint LN = 4;
  const uint BM = 128;
  const uint BN = 128;
  constexpr uint WM = 64;
  constexpr uint WN = 64;
  dim3 gridDim(ceil_div(N, BN), ceil_div(M, BM));
  dim3 blockDim((BM * BN) / ((WM / LM) * (WN / LN)));
  const uint MIN_BLOCKS = 3; // to preserve occupancy (or registers spill)
  k8_warptiling<BM, BN, BK, WM, WN, LM, LN, MIN_BLOCKS>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
