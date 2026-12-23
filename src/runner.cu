#include "common.cuh"
#include "kernels.cuh"
#include "runner.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <stdexcept>

void cuda_check(cudaError_t error, const char *file, int line) {
  if (error != cudaSuccess) {
    printf("[CUDA ERROR] at file %s:%d:\n%s\n", file, line,
           cudaGetErrorString(error));
    exit(EXIT_FAILURE);
  }
};

void cuda_device_info() {
  int deviceId;

  cudaGetDevice(&deviceId);

  cudaDeviceProp props{};
  cudaGetDeviceProperties(&props, deviceId);

  printf("Device ID: %d\n\
    Name: %s\n\
    Compute Capability: %d.%d\n\
    memoryBusWidth: %d\n\
    maxThreadsPerBlock: %d\n\
    maxThreadsPerMultiProcessor: %d\n\
    maxRegsPerBlock: %d\n\
    maxRegsPerMultiProcessor: %d\n\
    totalGlobalMem: %zuMB\n\
    sharedMemPerBlock: %zuKB\n\
    sharedMemPerMultiprocessor: %zuKB\n\
    totalConstMem: %zuKB\n\
    multiProcessorCount: %d\n\
    Warp Size: %d\n",
         deviceId, props.name, props.major, props.minor, props.memoryBusWidth,
         props.maxThreadsPerBlock, props.maxThreadsPerMultiProcessor,
         props.regsPerBlock, props.regsPerMultiprocessor,
         props.totalGlobalMem / 1024 / 1024, props.sharedMemPerBlock / 1024,
         props.sharedMemPerMultiprocessor / 1024, props.totalConstMem / 1024,
         props.multiProcessorCount, props.warpSize);
};

void randomize_matrix(float *mat, int N) {
  // NOTICE: Use gettimeofday instead of srand((unsigned)time(NULL)); the time
  // precision is too low and the same random number is generated.
  struct timeval time{};
  gettimeofday(&time, nullptr);
  srand(time.tv_usec);
  for (int i = 0; i < N; i++) {
    float tmp = (float)(rand() % 5) + 0.01 * (rand() % 5);
    tmp = (rand() % 2 == 0) ? tmp : tmp * (-1.);
    mat[i] = tmp;
  }
}

void print_matrix(const float *A, int M, int N, std::ofstream &fs) {
  int i;
  fs << std::setprecision(2)
     << std::fixed; // Set floating-point precision and fixed notation
  fs << "[";
  for (i = 0; i < M * N; i++) {
    if ((i + 1) % N == 0)
      fs << std::setw(5) << A[i]; // Set field width and write the value
    else
      fs << std::setw(5) << A[i] << ", ";
    if ((i + 1) % N == 0) {
      if (i + 1 < M * N)
        fs << ";\n";
    }
  }
  fs << "]\n";
}

bool verify_matrix(float *matRef, float *matOut, int N) {
  double diff = 0.0;
  int i;
  for (i = 0; i < N; i++) {
    diff = std::fabs(matRef[i] - matOut[i]);
    if (isnan(diff) || diff > 0.01) {
      printf("Divergence! Should %5.2f, Is %5.2f (Diff %5.2f) at %d\n",
             matRef[i], matOut[i], diff, i);
      return false;
    }
  }
  return true;
}

void run_cublas_fp32(cublasHandle_t handle, int M, int N, int K, float alpha,
                     float *A, float *B, float beta, float *C) {
  // cuBLAS uses column-major order. So we change the order of our row-major A &
  // B, since (B^T*A^T)^T = (A*B)
  // This runs cuBLAS in full fp32 mode
  cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F,
               N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void run_k1_naive(int M, int N, int K, float alpha, float *A, float *B,
                  float beta, float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32, 32);
  k1_naive<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void run_k2_coalesce(int M, int N, int K, float alpha, float *A, float *B,
                     float beta, float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32 * 32);
  k2_coalesce<32><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void run_k2a_coalesce_indswap(int M, int N, int K, float alpha, float *A,
                             float *B, float beta, float *C) {
  // N and M are swapped on purpose
  dim3 gridDim(ceil_div(N, 32), ceil_div(M, 32));
  dim3 blockDim(32, 32);
  k2a_coalesce_indswap<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}


void run_k2b_coalesce_gridswap(int M, int N, int K, float alpha, float *A,
                              float *B, float beta, float *C) {
  dim3 gridDim(ceil_div(M, 32), ceil_div(N, 32));
  dim3 blockDim(32, 32);
  k2b_coalesce_gridswap<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}

void run_kernel(int kernel_num, int M, int N, int K, float alpha, float *A,
                float *B, float beta, float *C, cublasHandle_t handle) {
  switch (kernel_num) {
  case 0:
    run_cublas_fp32(handle, M, N, K, alpha, A, B, beta, C);
    break;
  case 1:
    run_k1_naive(M, N, K, alpha, A, B, beta, C);
    break;
  case 2:
    run_k2_coalesce(M, N, K, alpha, A, B, beta, C);
    break;
  case 21:
    run_k2a_coalesce_indswap(M, N, K, alpha, A, B, beta, C);
    break;
  case 22:
    run_k2b_coalesce_gridswap(M, N, K, alpha, A, B, beta, C);
    break;
  default:
    throw std::invalid_argument("Unknown kernel number");
  }
}
