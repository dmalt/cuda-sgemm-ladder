#pragma once

#include <common.cuh>
#include <cuda_runtime.h>

// K3c: identical to k3 EXCEPT rows of `As` are STRIDE floats apart. Only the
// first BLOCKSIZE floats of each row are used. STRIDE controls the alignment of
// the row starts, which decides how wide the vectorized loads can be.
template <const uint BLOCKSIZE, const uint STRIDE>
__global__ void k3c_shared_mem_stride(int M, int N, int K, float alpha,
                                      const float *A, const float *B,
                                      float beta, float *C) {
  static_assert(STRIDE >= BLOCKSIZE, "rows of As would overlap");

  __shared__ float As[BLOCKSIZE * STRIDE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % BLOCKSIZE;
  const uint tRow = threadIdx.x / BLOCKSIZE;

  A += bkRow * BLOCKSIZE * K;
  B += bkCol * BLOCKSIZE;
  C += BLOCKSIZE * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    As[tRow * STRIDE + tCol] = A[tRow * K + tCol];
    Bs[tRow * BLOCKSIZE + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int iDot = 0; iDot < BLOCKSIZE; iDot++) {
      acc += As[tRow * STRIDE + iDot] * Bs[iDot * BLOCKSIZE + tCol];
    }
    __syncthreads();
  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}

template <const uint STRIDE>
void run_k3c(int M, int N, int K, float alpha, float *A, float *B, float beta,
             float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32 * 32);
  cudaFuncSetAttribute(k3c_shared_mem_stride<32, STRIDE>,
                       cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  k3c_shared_mem_stride<32, STRIDE>
      <<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}
