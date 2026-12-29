# CUDA SGEMM Ladder

CUDA matrix multiplication kernels, from naive to warp tiling. Code for
[my blog post](https://dmalt.github.io/posts/sgemm/).

## Run on Google Colab (no GPU needed)

One-time setup (Linux or macOS):

```sh
uv tool install google-colab-cli
colab sessions           # prints a Google login link, paste the code back
ssh-keygen -t ed25519    # skip if you already have ~/.ssh/id_ed25519.pub
```

Then:

```sh
make rsetup              # start a T4 session and clone this repo there
make rcheck KERNEL=8b    # compare the result with cuBLAS
make rprofile KERNEL=8b  # download an Nsight Compute report to benchmark_results/
make rstop               # shut the session down
```

Colab runs the code from GitHub. To run your own changes, set `REPO_URL` in the
`Makefile` to your fork, push, and run `make rclone`.

## Run locally

Needs an NVIDIA GPU, the CUDA toolkit and CMake 3.19+. For non-Turing GPUs,
change `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`.

```sh
make check KERNEL=8b
make bench KERNEL=8b SIZE=2048  # default size is 4096
make profile KERNEL=8b
```

Run `./build/sgemm` to list the available kernels and sizes.

## Credits

Based on Simon Boehm's [article](https://siboehm.com/articles/22/CUDA-MMM) and
[code](https://github.com/siboehm/SGEMM_CUDA).
The first drafts of these kernels are in [my fork](https://github.com/dmalt/SGEMM_CUDA)
of that repo.
