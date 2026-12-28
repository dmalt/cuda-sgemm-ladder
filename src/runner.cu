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

#define cuda_check(err) (cuda_check(err, __FILE__, __LINE__))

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

MatricesHost make_rand_matrices(int max_size, float alpha, float beta) {
  MatricesHost m;
  const size_t s = sizeof(float) * max_size * max_size;
  m.M = max_size;
  m.N = max_size;
  m.K = max_size;
  m.A = (float *)malloc(s);
  m.B = (float *)malloc(s);
  m.C = (float *)malloc(s);
  m.alpha = alpha;
  m.beta = beta;

  randomize_matrix(m.A, max_size * max_size);
  randomize_matrix(m.B, max_size * max_size);
  randomize_matrix(m.C, max_size * max_size);
  return m;
}

void free_matrices(MatricesHost &mh) {
  free(mh.A);
  free(mh.B);
  free(mh.C);
  mh.A = nullptr;
  mh.B = nullptr;
  mh.C = nullptr;
}

MatricesDevice to_device(const MatricesHost &mh) {
  MatricesDevice md;
  const size_t sA = sizeof(float) * mh.M * mh.K;
  const size_t sB = sizeof(float) * mh.K * mh.N;
  const size_t sC = sizeof(float) * mh.M * mh.N;

  cuda_check(cudaMalloc((void **)&md.dA, sA));
  cuda_check(cudaMalloc((void **)&md.dB, sB));
  cuda_check(cudaMalloc((void **)&md.dC, sC));

  cuda_check(cudaMemcpy(md.dA, mh.A, sA, cudaMemcpyHostToDevice));
  cuda_check(cudaMemcpy(md.dB, mh.B, sB, cudaMemcpyHostToDevice));
  cuda_check(cudaMemcpy(md.dC, mh.C, sC, cudaMemcpyHostToDevice));

  md.M = mh.M;
  md.N = mh.N;
  md.K = mh.K;
  md.alpha = mh.alpha;
  md.beta = mh.beta;
  return md;
}

void free_matrices(MatricesDevice &md) {
  cudaFree(md.dA);
  cudaFree(md.dB);
  cudaFree(md.dC);
}

void run_cublas_fp32(cublasHandle_t handle, MatricesDevice &md) {
  // cuBLAS uses column-major order. So we change the order of our row-major A &
  // B, since (B^T*A^T)^T = (A*B)
  // This runs cuBLAS in full fp32 mode
  cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, md.N, md.M, md.K, &md.alpha,
               md.dB, CUDA_R_32F, md.N, md.dA, CUDA_R_32F, md.K, &md.beta,
               md.dC, CUDA_R_32F, md.N, CUBLAS_COMPUTE_32F,
               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void run_kernel(int kernel_num, MatricesDevice &md) {
  switch (kernel_num) {
  case 1:
    run_k1(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 2:
    run_k2(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 21:
    run_k2a(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 22:
    run_k2b(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 3:
    run_k3(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 31:
    run_k3a(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 32:
    run_k3b(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 33:
    run_k3c<43>(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 34:
    run_k3c<46>(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 35:
    run_k3c<48>(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 4:
    run_k4(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 5:
    run_k5(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 6:
    run_k6(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 7:
    run_k7(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 8:
    run_k8(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 81:
    run_k8a(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  case 82:
    run_k8b(md.M, md.N, md.K, md.alpha, md.dA, md.dB, md.beta, md.dC);
    break;
  default:
    throw std::invalid_argument("Unknown kernel number");
  }
}
