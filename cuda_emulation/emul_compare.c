//
// Test of the CUDA kernel (executed on the CPU, see README.txt): the set of hits found by the kernel for a range of
// values of x must be exactly the same as the one found by direct evaluation (reference code, no tricks)
//
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aad_data_types.h"
#include "aad_utilities.h"
#include "aad_a1_sha1.h"
#include "aad_a1_job.h"
#include "aad_a1_cuda_job.h"
#include "aad_a1_cuda_host.h"

typedef unsigned int u32;
extern struct { unsigned int x,y,z; } threadIdx,blockIdx,blockDim;
extern void sha1_search_1(u32 *,const u32 *,u32,u32);
extern void sha1_search_2(u32 *,const u32 *,u32,u32);

static int cmp(const void *a,const void *b)
{
  u64_t x = *(const u64_t *)a,y = *(const u64_t *)b;
  return (x < y) ? -1 : (x > y);
}

static int test_job(a1_job_t *J,const char *label,u64_t x_hi_base)
{
  const int inner = 8,n_blocks = 2;
  static u32 job[A1C_WORDS],storage[A1C_STORAGE_WORDS];
  static u64_t ref[1 << 16],ker[1 << 16];
  int n_ref = 0,n_ker = 0;

  a1c_make_job_data(J,inner,job);
  // kernel (all the threads of the grid), the storage area is the same for all
  storage[0] = 1u;
  blockDim.x = RECOMENDED_CUDA_BLOCK_SIZE;
  for(int b = 0;b < n_blocks;b++)
    for(unsigned int t = 0;t < blockDim.x;t++)
    {
      blockIdx.x = (unsigned int)b;
      threadIdx.x = t;
      if(J->n_chunks == 1)
        sha1_search_1(storage,job,(u32)x_hi_base,(u32)(x_hi_base >> 32));
      else
        sha1_search_2(storage,job,(u32)x_hi_base,(u32)(x_hi_base >> 32));
    }
  for(u32 i = 1u;i + 1u < storage[0] && i + 1u < A1C_STORAGE_WORDS;i += 2u)
    ker[n_ker++] = (u64_t)storage[i] | ((u64_t)storage[i + 1u] << 32);
  // reference: all values of x covered by the grid
  for(u64_t x = x_hi_base << inner;x < (x_hi_base + (u64_t)(n_blocks * RECOMENDED_CUDA_BLOCK_SIZE)) << inner;x++)
  {
    u32_t cfg[A1_MAX_CHUNKS][16],hash[5];
    a1_config(J,x,cfg);
    for(int k = 0;k < 5;k++)
      hash[k] = J->H[k];
    for(int c = 0;c < J->n_chunks;c++)
      sha1_update(cfg[c],hash);
    if((hash[4] & A1_ZMASK) == 0u)
      ref[n_ref++] = x;
  }
  qsort((void *)ker,(size_t)n_ker,sizeof(u64_t),cmp);
  qsort((void *)ref,(size_t)n_ref,sizeof(u64_t),cmp);
  if(n_ker != n_ref || memcmp((const void *)ker,(const void *)ref,(size_t)n_ref * sizeof(u64_t)) != 0)
  {
    printf("  %-34s x_hi_base=%-12lu FAILED: kernel found %d hits, reference %d hits\n",label,(unsigned long)x_hi_base,n_ker,n_ref);
    return 1;
  }
  printf("  %-34s x_hi_base=%-12lu ok (%d hits, %d chunk%s)\n",label,(unsigned long)x_hi_base,n_ref,J->n_chunks,(J->n_chunks == 1) ? "" : "s");
  return 0;
}

int main(int argc,char **argv)
{
  int failures = 0;
  static const u64_t bases[3] = { 0ul,(1ul << 20) + 3ul,(1ul << 31) + 12345ul * 256ul }; // the last one has bits above bit 32 of x_hi... (x_hi << 8)

  for(int i = 1;i < argc;i++)
  {
    a1_job_t J;
    if(a1_job_from_file(&J,argv[i]) != 0)
      return 1;
    for(int b = 0;b < 3;b++)
      failures += test_job(&J,J.type_name,bases[b]);
  }
  { // two chunks: PPM with 5 bytes in the last chunk
    a1_job_t J;
    char header[32];
    int w = 100,h = 100,hdr;
    size_t n;
    u08_t *buf;
    do
    {
      h++;
      hdr = (int)snprintf(header,sizeof(header),"P6\n%d %d\n255\n",w,h);
      n = (size_t)hdr + 3u * (size_t)w * (size_t)h;
    }
    while(n % 64u != 5u);
    buf = (u08_t *)calloc(n + 1u,1u);
    memcpy((void *)buf,(const void *)header,(size_t)hdr);
    for(size_t i = (size_t)hdr;i < n;i++)
      buf[i] = random_byte();
    if(a1_job_create(&J,A1_PPM,buf,n) != 0)
      return 1;
    for(int b = 0;b < 3;b++)
      failures += test_job(&J,"ppm with 2 chunks",bases[b]);
  }
  printf("%s\n",(failures == 0) ? "CUDA KERNEL EMULATION: ALL TESTS PASSED" : "CUDA KERNEL EMULATION: SOME TESTS FAILED");
  return (failures != 0);
}
