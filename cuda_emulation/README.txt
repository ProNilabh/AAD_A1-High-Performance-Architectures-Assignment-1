CPU emulation of the CUDA code (no GPU needed)
==============================================

The sandbox where this assignment was developed has no GPU and no CUDA toolkit, so the CUDA code could not be
run on a real device.  To test the logic of the kernel (Gray code walk, XOR masks, atomic storage area, mapping from
thread numbers to values of x) and of the host program, the following was done (see "make test_cuda_emul"):

  * aad_a1_cuda_kernel.cu is compiled as C++ by g++ (aad_a1_cuda_emul.h defines __global__, threadIdx, atomicAdd(), ...);
  * fake_cuda_driver.c implements the few CUDA driver API functions used by aad_cuda_utilities.h:
    "device" memory is host memory and cuLaunchKernel() calls the kernel once for each thread of the grid;
  * the real host program (aad_a1_cuda.c) is compiled against cuda.h of this directory and linked with the fake driver.

The test is built with a small number of zero bits (24), otherwise the CPU emulation would take too long; it checks
that every hit reported by the kernel emulation is a real hit.  It does NOT test the nvcc compilation of the kernel
nor the GPU performance.
Both were checked later on a real GPU (NVIDIA GeForce GTX 1650, CUDA 13.5): see results/bench_cuda.log.
