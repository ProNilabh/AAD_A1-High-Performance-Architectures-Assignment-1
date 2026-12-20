//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// Definitions that allow aad_a1_cuda_kernel.cu to be compiled by a C++ compiler and executed on the CPU
// (see cuda_emulation/README.txt); it is used only to test the logic of the kernel without a GPU
//

#ifndef AAD_A1_CUDA_EMUL
#define AAD_A1_CUDA_EMUL

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)

struct a1_dim3_emul { unsigned int x,y,z; };
extern "C"
{
  a1_dim3_emul threadIdx = { 0u,0u,0u };
  a1_dim3_emul blockIdx  = { 0u,0u,0u };
  a1_dim3_emul blockDim  = { 128u,1u,1u };
}

static inline int __ffs(int x) { return __builtin_ffs(x); }
static inline unsigned int atomicAdd(unsigned int *address,unsigned int value)
{
  unsigned int old = *address;
  *address += value;
  return old;
}

#endif
