//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// OpenCL kernel of the SHA1 hash search (the same algorithm as the CUDA kernel, aad_a1_cuda_kernel.cu)
//
// Each work-item searches 2^inner_bits values of x (x = (work_item_number << inner_bits) | gray_code(step)); in each
// step one bit of x changes, which changes the data of the SHA1 chunk(s) by a constant XOR mask (see aad_a1_job.h).
//
// The only data transferred back to the host is the "storage area" (4 KiB): storage_area[0] is the index of the
// first free word (the host sets it to 1 before each launch) and each hit uses two words (the 40-bit value of x).
// atomic_add() is used to reserve space for the hits.
//
// The host compiles this file with  -I. -DNC=<number of chunks that depend on x> -DA1_ZMASK=<mask>
// kernel arguments: storage area, job data (see aad_a1_cuda_job.h), x_hi_lo and x_hi_hi: the 64-bit number of
// the first work-item of the launch
//

#include "aad_a1_sha1.h"
#include "aad_a1_cuda_job.h"

#define T                uint
#define C(c)             (c)
#define ROTATE(x,n)      (((x) << (n)) | ((x) >> (32 - (n))))
#define CHUNK_DATA(idx)  cw[ch][idx]
#define HASH(idx)        hs[idx]

__kernel void sha1_search(__global uint *storage_area,__global const uint *job,uint x_hi_lo,uint x_hi_hi)
{
  const uint inner_bits = job[A1C_OFF_INNER];
  const uint n_steps = 1u << inner_bits;
  const ulong x_high = (((ulong)x_hi_hi << 32) | (ulong)x_hi_lo) + (ulong)get_global_id(0); // number of this work-item
  const ulong x_base = x_high << inner_bits;                                                // x without the inner bits
  uint hv[5],cw[NC][16];

  // SHA1 state and initial chunk data
  for(int i = 0;i < 5;i++)
    hv[i] = job[A1C_OFF_H + i];
  for(int c = 0;c < NC;c++)
    for(int i = 0;i < 16;i++)
      cw[c][i] = job[A1C_OFF_BASE + 16 * c + i];
  for(uint k = inner_bits;k < A1C_NBITS;k++)
    if(((x_base >> k) & 1ul) != 0ul)
      for(int c = 0;c < NC;c++)
        for(int i = 0;i < 16;i++)
          cw[c][i] ^= job[A1C_OFF_TABLE + 48 * k + 16 * c + i];
  // walk through the inner bits in Gray code order
  uint step = 0u;
  while(1)
  {
    uint hs[5],h4;

    for(int i = 0;i < 5;i++)
      hs[i] = hv[i];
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
      const uint idx = atomic_add((volatile __global uint *)storage_area,2u); // reserve space for one more hit (2 words)
      if(idx < (uint)A1C_STORAGE_WORDS - 2u)                                  // do not write outside of the storage area
      {
        const ulong x = x_base | (ulong)(step ^ (step >> 1));
        storage_area[idx + 0u] = (uint)x;
        storage_area[idx + 1u] = (uint)(x >> 32);
      }
    }
    step++;
    if(step == n_steps)
      break;
    {
      const uint flip = 31u - clz(step & (0u - step)); // the bit that changes in the Gray code
      for(int c = 0;c < NC;c++)
        for(int i = 0;i < 16;i++)
          cw[c][i] ^= job[A1C_OFF_TABLE + 48 * flip + 16 * c + i];
    }
  }
}
