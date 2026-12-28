#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <optional>
#include <runner.cuh>
#include <vector>

#define cuda_check(err) (cuda_check(err, __FILE__, __LINE__))

const std::string errLogFile = "matrixValidationFailure.txt";
const int MAX_KERNEL = 82;

// cuBLAS FLOPs ceiling is reached at 8192
// const std::vector<int> SIZE = {128, 256, 512, 1024, 2048, 4096};
const std::vector<int> SIZE = {4096};

// Verify the correctness of the calculation
void check_correct(cublasHandle_t handle, const MatricesHost &mh,
                   MatricesDevice &md, int kernel) {
  const size_t bytes = sizeof(float) * mh.M * mh.N;

  run_cublas_fp32(handle, md);
  float *c_ref = (float *)malloc(bytes);
  cuda_check(cudaMemcpy(c_ref, md.dC, bytes, cudaMemcpyDeviceToHost));

  cuda_check(cudaMemcpy(md.dC, mh.C, bytes, cudaMemcpyHostToDevice));
  run_kernel(kernel, md);
  float *c_out = (float *)malloc(bytes);
  cuda_check(cudaMemcpy(c_out, md.dC, bytes, cudaMemcpyDeviceToHost));

  cuda_check(cudaDeviceSynchronize());
  cuda_check(cudaGetLastError()); // Check for async errors during kernel run

  if (!verify_matrix(c_ref, c_out, mh.M * mh.N)) {
    std::cout << "Failed the correctness check against cuBLAS." << std::endl;
    if (mh.M <= 128) {
      std::cout << " Logging faulty output into " << errLogFile << "\n";
      std::ofstream fs;
      fs.open(errLogFile);
      fs << "A:\n";
      print_matrix(mh.A, mh.M, mh.N, fs);
      fs << "B:\n";
      print_matrix(mh.B, mh.M, mh.N, fs);
      fs << "C:\n";
      print_matrix(c_out, mh.M, mh.N, fs);
      fs << "Should:\n";
      print_matrix(c_ref, mh.M, mh.N, fs);
    }
    exit(EXIT_FAILURE);
  }

  free(c_ref);
  free(c_out);
}

enum Mode {
  Run,
  Check,
  Bench,
};

struct Config {
  int kernel;
  Mode mode = Mode::Run;
  int reps = 50;
};

std::optional<Mode> from_str(const std::string &s) {
  if (s == "--run") {
    return Mode::Run;
  } else if (s == "--check") {
    return Mode::Check;
  } else if (s == "--bench") {
    return Mode::Bench;
  }
  return std::nullopt;
}
void usage(const char *prog) {
  std::cerr
      << "Usage: " << prog << " KERNEL_NUM [--run|--check|--bench] [--reps N]\n"
      << "  KERNEL_NUM  0-" << MAX_KERNEL << " (0 = cuBLAS)\n"
      << "  --run       one launch, no check (default)\n"
      << "  --check     compare against cuBLAS\n"
      << "  --bench     time --reps launches after a warm-up (default 50)\n";
}

Config parse_args(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "Please select a kernel (range 0 - " << MAX_KERNEL
              << ", 0 for NVIDIA cuBLAS)" << std::endl;
    usage(argv[0]);
    exit(EXIT_FAILURE);
  }

  if (argc == 2 && std::string(argv[1]) == "--info") {
    cuda_device_info();
    exit(EXIT_SUCCESS);
  }

  Config cfg;
  try {
    cfg.kernel = std::stoi(argv[1]);
  } catch (const std::exception &) {
    std::cout << "Bad argument: " << argv[1] << std::endl;
    usage(argv[0]);
    exit(EXIT_FAILURE);
  }

  if (cfg.kernel < 0 || cfg.kernel > MAX_KERNEL) {
    std::cerr << "Please enter a valid kernel number (0-" << MAX_KERNEL << ")"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--reps" && i + 1 < argc) {
      cfg.reps = std::stoi(argv[++i]);
    } else if (auto mode = from_str(arg)) {
      cfg.mode = *mode;
    } else {
      std::cerr << "Unknown argument " << arg << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  return cfg;
}

template <typename Launch> float benchmark(Launch launch, int repeat_times) {

  // Using cudaEvent for gpu stream timing, cudaEvent is equivalent to
  // publishing event tasks in the target stream
  float elapsed_time;
  cudaEvent_t beg, end;
  cudaEventCreate(&beg);
  cudaEventCreate(&end);

  // Warmup run
  launch();

  cudaEventRecord(beg);
  for (int j = 0; j < repeat_times; j++) {
    // We don't reset dC between runs to save time
    launch();
  }
  cudaEventRecord(end);
  cudaEventSynchronize(beg);
  cudaEventSynchronize(end);
  cudaEventElapsedTime(&elapsed_time, beg, end);
  elapsed_time /= 1000.; // Convert to seconds
  return elapsed_time / repeat_times;
}

void report(int M, int N, int K, float avg_sec) {
  float gflops = 2.0 * M * N * K * 1e-9;
  printf("Average elapsed time: (%7.6f) s, performance: (%7.1f) GFLOPS. size: "
         "(%d).\n",
         avg_sec, gflops / avg_sec, M);
  fflush(stdout);
}

int main(int argc, char **argv) {
  Config cfg = parse_args(argc, argv);

  int deviceIdx = 0;
  if (getenv("DEVICE") != NULL) {
    deviceIdx = atoi(getenv("DEVICE"));
  }
  cuda_check(cudaSetDevice(deviceIdx));

  printf("Running kernel %d on device %d.\n", cfg.kernel, deviceIdx);

  long m, n, k, max_size;
  max_size = SIZE[SIZE.size() - 1];
  std::cout << "Max size: " << max_size << std::endl;

  float alpha = 0.5, beta = 3.0; // GEMM input parameters, C=α*AB+β*C

  MatricesHost mh = make_rand_matrices(max_size, alpha, beta);
  MatricesDevice md = to_device(mh);

  const bool need_handle = cfg.kernel == 0 || cfg.mode == Mode::Check;
  cublasHandle_t handle = nullptr;
  if (need_handle && cublasCreate(&handle)) {
    std::cerr << "Create cublas handle error." << std::endl;
    exit(EXIT_FAILURE);
  };

  auto launch = [&] {
    cfg.kernel == 0 ? run_cublas_fp32(handle, md) : run_kernel(cfg.kernel, md);
  };
  for (int size : SIZE) {
    m = n = k = size;

    std::cout << "dimensions(m=n=k) " << m << ", alpha: " << alpha
              << ", beta: " << beta << std::endl;
    if (cfg.kernel == 0 && cfg.mode == Mode::Check) {

      std::cout << "Checking cuBLAS against itself is not supported"
                << std::endl;
      exit(EXIT_FAILURE);
    }

    switch (cfg.mode) {
    case Mode::Check:
      check_correct(handle, mh, md, cfg.kernel);
      std::cout << "Kernel " << cfg.kernel << " is OK." << std::endl;
      break;
    case Mode::Bench: {
      float avg_sec = benchmark(launch, cfg.reps);
      report(mh.M, mh.N, mh.K, avg_sec);
      break;
    }
    case Mode::Run:
      launch();
      break;
    }

    cuda_check(cudaDeviceSynchronize());
    cuda_check(cudaGetLastError());
  }

  free_matrices(mh);
  free_matrices(md);

  if (need_handle)
    cublasDestroy(handle);

  return 0;
};
