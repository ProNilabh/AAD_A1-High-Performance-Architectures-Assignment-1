//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// CUDA kernel of the SHA1 hash search
//
// Each CUDA thread searches 2^inner_bits values of x (x = (thread_number << inner_bits) | gray_code(step)); the
// data of the SHA1 chunk(s) that depend on x is kept in registers and, in each step, one bit of x changes, which
// changes the data by a constant XOR mask (see aad_a1_job.h).  The initial data of each thread (inner bits = 0)
// is obtained from the data for x = 0 using the XOR masks of the higher bits of x.
//
// The only data transferred back to the host is the "storage area" (4 KiB): storage_area[0] is the index of the
// first free word (it must be initialized with 1 before each kernel launch) and each hit uses two words (the
// 40-bit value of x).  Atomic operations are used to reserve space for the hits.
//
// The job data is read from global memory (all the threads of a warp read the same address in each step, so
// the access is a broadcast); the data of the SHA1 chunks and of the SHA1 state is kept in registers because all
// indices are compile time constants after loop unrolling (the number of chunks is a template parameter).
//
// kernel arguments: storage area, job data (see aad_a1_cuda_job.h), x_hi_lo and x_hi_hi: the 64-bit number of
// the first thread of the launch (a multiple of the number of threads of the launch)
//

#include "aad_a1_sha1.h"
#include "aad_a1_cuda_job.h"

typedef unsigned int u32_t;
typedef unsigned long long u64_t;

#define T                u32_t
#define C(c)             (c)
#define ROTATE(x,n)      (((x) << (n)) | ((x) >> (32 - (n))))
#define CHUNK_DATA(idx)  cw[ch][idx]
#define HASH(idx)        hs[idx]

template<int NC>
__device__ __forceinline__ void a1_search_body(u32_t *storage_area,const u32_t *__restrict__ job,u32_t x_hi_lo,u32_t x_hi_hi)
{
  const u32_t inner_bits = job[A1C_OFF_INNER];
  const u32_t n_steps = 1u << inner_bits;
  const u32_t n = (u32_t)threadIdx.x + (u32_t)blockDim.x * (u32_t)blockIdx.x;
  const u64_t x_high = (((u64_t)x_hi_hi << 32) | (u64_t)x_hi_lo) + (u64_t)n; // number of this thread
  const u64_t x_base = x_high << inner_bits;                                   // x without the inner bits
  u32_t hv[5],cw[NC][16];

  // SHA1 state and initial chunk data
# pragma unroll
  for(int i = 0;i < 5;i++)
    hv[i] = job[A1C_OFF_H + i];
# pragma unroll
  for(int c = 0;c < NC;c++)
#   pragma unroll
    for(int i = 0;i < 16;i++)
      cw[c][i] = job[A1C_OFF_BASE + 16 * c + i];
  for(u32_t k = inner_bits;k < A1C_NBITS;k++)
    if(((x_base >> k) & 1ull) != 0ull)
    {
#     pragma unroll
      for(int c = 0;c < NC;c++)
#       pragma unroll
        for(int i = 0;i < 16;i++)
          cw[c][i] ^= job[A1C_OFF_TABLE + 48 * k + 16 * c + i];
    }
  // walk through the inner bits in Gray code order
  u32_t step = 0u;
  while(true)
  {
    u32_t hs[5],h4;

#   pragma unroll
    for(int i = 0;i < 5;i++)
      hs[i] = hv[i];
#   pragma unroll
    for(int ch = 0;ch < NC - 1;ch++)
    {
      A1_LOAD();
      A1_ROUNDS_0_75();
      A1_ROUNDS_76_79_AND_STORE();
    }
    {
      const int ch = NC - 1;
      A1_LOAD();
      A1_ROUNDS_0_75();
      h4 = A1_FINAL_H4();
    }
    if((h4 & A1_ZMASK) == 0u)
    {
      const u32_t idx = atomicAdd(storage_area,2u); // reserve space for one more solution (2 words)
      if(idx < (u32_t)A1C_STORAGE_WORDS - 2u)       // make sure we do not write outside of the storage area
      {
        const u64_t x = x_base | (u64_t)(step ^ (step >> 1));
        storage_area[idx + 0u] = (u32_t)x;
        storage_area[idx + 1u] = (u32_t)(x >> 32);
      }
    }
    step++;
    if(step == n_steps)
      break;
    {
      const u32_t flip = (u32_t)__ffs((int)step) - 1u; // the bit that changes in the Gray code
#     pragma unroll
      for(int c = 0;c < NC;c++)
#       pragma unroll
        for(int i = 0;i < 16;i++)
          cw[c][i] ^= job[A1C_OFF_TABLE + 48 * flip + 16 * c + i];
    }
  }
}

extern "C" __global__ __launch_bounds__(RECOMENDED_CUDA_BLOCK_SIZE,1)
void sha1_search_1(u32_t *storage_area,const u32_t *__restrict__ job,u32_t x_hi_lo,u32_t x_hi_hi)
{
  a1_search_body<1>(storage_area,job,x_hi_lo,x_hi_hi);
}

extern "C" __global__ __launch_bounds__(RECOMENDED_CUDA_BLOCK_SIZE,1)
void sha1_search_2(u32_t *storage_area,const u32_t *__restrict__ job,u32_t x_hi_lo,u32_t x_hi_hi)
{
  a1_search_body<2>(storage_area,job,x_hi_lo,x_hi_hi);
}

extern "C" __global__ __launch_bounds__(RECOMENDED_CUDA_BLOCK_SIZE,1)
void sha1_search_3(u32_t *storage_area,const u32_t *__restrict__ job,u32_t x_hi_lo,u32_t x_hi_hi)
{
  a1_search_body<3>(storage_area,job,x_hi_lo,x_hi_hi);
}
