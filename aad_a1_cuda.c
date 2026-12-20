//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// CUDA version of the search (host code; the kernel is in aad_a1_cuda_kernel.cu)
//
//   aad_a1_cuda search <input file> <output file> [-d device] [-g grid_blocks] [-i inner_bits] [-s first_launch]
//   aad_a1_cuda bench  <input file> [-t seconds] [-d device] [-g grid_blocks] [-i inner_bits]
//   aad_a1_cuda best   <input file> <output file> [-d device] [-g grid_blocks] [-i inner_bits] [-s first_launch] [-e end_launch]
//
// The "best" command does not stop at the first hit: it goes through the entire search space (all the 2^40 values
// of x, unless -s and -e are used), counts the hits, computes the complete SHA1 of the file of each one and
// writes the file whose hash has the largest number of trailing zero bits.
//
// Each kernel launch uses grid_blocks * 128 threads, each one searching 2^inner_bits values of x; the only data
// copied between the host and the device in each launch is the 4 KiB storage area (see the assignment text)
//

#define _GNU_SOURCE
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "aad_data_types.h"
#include "aad_utilities.h"
#include "aad_a1_sha1.h"
#include "aad_a1_job.h"
#include "aad_a1_cuda_compat.h" // must come before aad_cuda_utilities.h (CUDA 13)
#include "aad_cuda_utilities.h"
#include "aad_a1_cuda_host.h"

static double wall_seconds(void)
{
  struct timespec ts;

  (void)clock_gettime(CLOCK_MONOTONIC,&ts);
  return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static int trailing_zero_bits(const u32_t hash[5])
{
  int n = 0;

  for(int i = 4;i >= 0;i--)
  {
    if(hash[i] == 0u)
      n += 32;
    else
    {
      n += __builtin_ctz(hash[i]);
      break;
    }
  }
  return n;
}

static int run(const char *input,const char *output,double seconds,int device,u32_t grid_blocks,int inner_bits,u64_t first_launch,int best_mode,u64_t end_launch)
{
  u64_t n_hits = 0ul,best_x = 0ul;
  int best_zeros = -1;
  double last_report = 0.0;
  a1_job_t J;
  cuda_data_t cd;
  char kernel_name[32];
  u32_t *storage_area,*job_data,x_hi_lo,x_hi_hi;
  u64_t n_threads,n_launches,launch,done = 0ul;
  double t0,elapsed;

  if(a1_job_from_file(&J,input) != 0)
    return 1;
  if(inner_bits < 1 || inner_bits > 24 || grid_blocks < 1u)
  {
    fprintf(stderr,"bad grid size or number of inner bits\n");
    return 1;
  }
  n_threads = (u64_t)grid_blocks * (u64_t)RECOMENDED_CUDA_BLOCK_SIZE;
  n_launches = (1ul << (A1_NBITS - inner_bits)) / n_threads; // the search space is 2^40
  if(best_mode && end_launch > 0ul && end_launch < n_launches)
    n_launches = end_launch;
  // initialize CUDA: storage area (device_data[0]) and job data (device_data[1])
  snprintf(kernel_name,sizeof(kernel_name),"sha1_search_%d",J.n_chunks);
  cd.device_number = device;
  cd.cubin_file_name = "aad_a1_cuda_kernel.cubin";
  cd.kernel_name = kernel_name;
  cd.data_size[0] = (u32_t)A1C_STORAGE_WORDS * (u32_t)sizeof(u32_t);
  cd.data_size[1] = (u32_t)A1C_WORDS * (u32_t)sizeof(u32_t);
  initialize_cuda(&cd);
  storage_area = (u32_t *)cd.host_data[0];
  job_data = (u32_t *)cd.host_data[1];
  a1c_make_job_data(&J,inner_bits,job_data);
  host_to_device_copy(&cd,1); // the job data is copied only once
  cd.grid_dim_x = grid_blocks;
  cd.block_dim_x = (u32_t)RECOMENDED_CUDA_BLOCK_SIZE;
  cd.n_kernel_arguments = 4;
  cd.arg[0] = &cd.device_data[0];
  cd.arg[1] = &cd.device_data[1];
  cd.arg[2] = &x_hi_lo;
  cd.arg[3] = &x_hi_hi;
  printf("%s: %s file, %d SHA1 chunk%s per attempt, %lu threads per launch, 2^%d values of x per thread\n",input,J.type_name,J.n_chunks,(J.n_chunks == 1) ? "" : "s",(unsigned long)n_threads,inner_bits);
  t0 = wall_seconds();
  for(launch = first_launch;launch < n_launches;launch++)
  {
    u64_t x_hi = launch * n_threads;

    x_hi_lo = (u32_t)x_hi;
    x_hi_hi = (u32_t)(x_hi >> 32);
    storage_area[0] = 1u; // first free word
    host_to_device_copy(&cd,0);
    launch_kernel(&cd);
    device_to_host_copy(&cd,0);
    done++;
    elapsed = wall_seconds() - t0;
    if(seconds > 0.0)
    { // benchmark
      if(elapsed >= seconds)
        break;
      continue;
    }
    if(best_mode)
    { // keep the hit whose complete hash has more trailing zero bits (the smallest x in case of a tie)
      u32_t n_words = (storage_area[0] < (u32_t)A1C_STORAGE_WORDS) ? storage_area[0] : (u32_t)A1C_STORAGE_WORDS;

      for(u32_t idx = 1u;idx + 1u < n_words;idx += 2u)
      {
        u64_t x = (u64_t)storage_area[idx] | ((u64_t)storage_area[idx + 1u] << 32);
        u32_t hash[5];
        int zeros;

        a1_apply(&J,x);
        a1_sha1(J.file,J.file_size,hash);
        if((hash[4] & A1_ZMASK) != 0u)
        {
          fprintf(stderr,"the hit x = %lu is not a real hit\n",(unsigned long)x);
          terminate_cuda(&cd);
          return 1;
        }
        zeros = trailing_zero_bits(hash);
        n_hits++;
        if(zeros > best_zeros || (zeros == best_zeros && x < best_x))
        {
          best_zeros = zeros;
          best_x = x;
          printf("  [%7.1f s] hit number %lu: x = %lu, %d trailing zero bits (the best so far)\n",elapsed,(unsigned long)n_hits,(unsigned long)x,zeros);
        }
      }
      if(elapsed - last_report >= 30.0)
      {
        last_report = elapsed;
        printf("  [%7.1f s] %lu of %lu launches done, %lu hits\n",elapsed,(unsigned long)(launch + 1ul),(unsigned long)n_launches,(unsigned long)n_hits);
        fflush(stdout);
      }
      continue;
    }
    if(storage_area[0] > 1u)
    { // at least one hit: use the one with the smallest x
      u32_t n_words = (storage_area[0] < (u32_t)A1C_STORAGE_WORDS) ? storage_area[0] : (u32_t)A1C_STORAGE_WORDS;
      u64_t best = ~0ul;
      u32_t hash[5];
      char s[48];

      for(u32_t idx = 1u;idx + 1u < n_words;idx += 2u)
      {
        u64_t x = (u64_t)storage_area[idx] | ((u64_t)storage_area[idx + 1u] << 32);
        if(x < best)
          best = x;
      }
      a1_apply(&J,best);
      a1_sha1(J.file,J.file_size,hash);
      a1_hash_to_string(hash,s);
      printf("hit for x = %lu after %lu launches, %.2f s, %.2f million chunk updates per second\n",(unsigned long)best,(unsigned long)done,elapsed,
             1.0e-6 * (double)done * (double)n_threads * (double)(1ul << inner_bits) * (double)J.n_chunks / elapsed);
      if((hash[4] & A1_ZMASK) != 0u)
      {
        fprintf(stderr,"the hit is not a real hit (hash %s)\n",s);
        terminate_cuda(&cd);
        return 1;
      }
      if(a1_write_file(output,J.file,J.file_size) != 0)
      {
        terminate_cuda(&cd);
        return 1;
      }
      printf("%s  %s\n",s,output);
      terminate_cuda(&cd);
      return 0;
    }
  }
  elapsed = wall_seconds() - t0;
  if(best_mode)
  {
    double searched = (double)done * (double)n_threads * (double)(1ul << inner_bits);
    u32_t hash[5];
    char s[48];
    int zmask_bits = 0;

    terminate_cuda(&cd);
    for(u32_t m = A1_ZMASK;m != 0u;m >>= 1)
      zmask_bits++;
    printf("searched %.0f values of x (2^%.2f) in %.2f s (%.2f million chunk updates per second): %lu hits with at least %d zero bits, %.1f expected\n",searched,log2(searched),elapsed,
           1.0e-6 * searched * (double)J.n_chunks / elapsed,(unsigned long)n_hits,zmask_bits,searched / pow(2.0,(double)zmask_bits));
    if(n_hits == 0ul)
      return 1;
    a1_apply(&J,best_x);
    a1_sha1(J.file,J.file_size,hash);
    a1_hash_to_string(hash,s);
    if(a1_write_file(output,J.file,J.file_size) != 0)
      return 1;
    printf("best: x = %lu, %d trailing zero bits\n%s  %s\n",(unsigned long)best_x,best_zeros,s,output);
    return 0;
  }
  if(seconds > 0.0)
  {
    double updates = (double)done * (double)n_threads * (double)(1ul << inner_bits) * (double)J.n_chunks;
    printf("bench cuda    %-3s %s: %lu launches, %.2f s: %.0f chunk updates (%.2f million per second, %.4g per minute)\n",J.type_name,cd.device_name,(unsigned long)done,elapsed,updates,1.0e-6 * updates / elapsed,60.0 * updates / elapsed);
    terminate_cuda(&cd);
    return 0;
  }
  fprintf(stderr,"no hit found\n");
  terminate_cuda(&cd);
  return 1;
}

int main(int argc,char **argv)
{
  int device = 0,inner_bits = 12;
  u32_t grid_blocks = 4096u;
  double seconds = 60.0;
  u64_t first_launch = 0ul,end_launch = 0ul;
  const char *args[4];
  int n_args = 0;

  for(int i = 1;i < argc;i++)
    if(i + 1 < argc && strcmp(argv[i],"-d") == 0)
      device = atoi(argv[++i]);
    else if(i + 1 < argc && strcmp(argv[i],"-g") == 0)
      grid_blocks = (u32_t)atoi(argv[++i]);
    else if(i + 1 < argc && strcmp(argv[i],"-i") == 0)
      inner_bits = atoi(argv[++i]);
    else if(i + 1 < argc && strcmp(argv[i],"-t") == 0)
      seconds = atof(argv[++i]);
    else if(i + 1 < argc && strcmp(argv[i],"-s") == 0)
      first_launch = (u64_t)strtoul(argv[++i],NULL,10);
    else if(i + 1 < argc && strcmp(argv[i],"-e") == 0)
      end_launch = (u64_t)strtoul(argv[++i],NULL,10);
    else if(n_args < 4)
      args[n_args++] = argv[i];
  if(n_args == 3 && strcmp(args[0],"search") == 0)
    return run(args[1],args[2],0.0,device,grid_blocks,inner_bits,first_launch,0,0ul);
  if(n_args == 3 && strcmp(args[0],"best") == 0)
    return run(args[1],args[2],0.0,device,grid_blocks,inner_bits,first_launch,1,end_launch);
  if(n_args == 2 && strcmp(args[0],"bench") == 0)
    return run(args[1],NULL,seconds,device,grid_blocks,inner_bits,first_launch,0,0ul);
  fprintf(stderr,"usage: aad_a1_cuda search <input> <output> [-d device] [-g grid_blocks] [-i inner_bits] [-s first_launch]\n"
                 "       aad_a1_cuda bench <input> [-t seconds] [-d device] [-g grid_blocks] [-i inner_bits]\n"
                 "       aad_a1_cuda best <input> <output> [-d device] [-g grid_blocks] [-i inner_bits] [-s first_launch] [-e end_launch]\n");
  return 1;
}
