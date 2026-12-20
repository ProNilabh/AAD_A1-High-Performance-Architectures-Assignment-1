//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// Modification of a PDF, PNG, PPM or JPEG file so that its SHA1 secure hash ends with (at least) 32 zero bits
//
//   aad_a1 search   <engine> <input file> <output file> [-j threads] [-s first_block]
//   aad_a1 bench    <engine> <input file> [-t seconds] [-j threads]
//   aad_a1 check    <file> ...
//   aad_a1 selftest <input file> ...         (only for builds with -DA1_ZMASK=<small mask>, see the makefile)
//   aad_a1 info
//
// engines: scalar, avx, avx2, avx512, shani (the ones that are supported by the processor/compiler options used)
// the file type is given by the extension of the input file (.pdf, .png, .ppm or .jpg)
//
// search space: 2^40 values of x, organized in blocks of 2^24 values (see aad_a1_engine_body.h)
// attempts are counted as SHA1 chunk updates (blocks * 2^24 * number of chunks that depend on x)
//
// OpenMP: each thread runs the selected (SIMD) engine on a different block
//

#define _GNU_SOURCE
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _OPENMP
# include <omp.h>
#endif
#include "aad_data_types.h"
#include "aad_utilities.h"
#include "aad_a1_engines.h"


//
// wall clock time
//

static double wall_seconds(void)
{
  struct timespec ts;

  (void)clock_gettime(CLOCK_MONOTONIC,&ts);
  return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

#include "aad_a1_net.h"


//
// search for a hit using several threads (OpenMP) --- each thread runs the engine on a block
//
//   time_limit <= 0: stop when a hit is found (or when all blocks have been searched)
//   time_limit  > 0: benchmark, hits are ignored, stop when the time limit expires
//
// returns 1 if a hit was found (its x is stored in *x_found), 0 otherwise
//

static int run_search(const a1_job_t *J,const a1_engine_t *engine,int n_threads,u64_t first_block,double time_limit,u64_t *x_found,u64_t *blocks_done,double *elapsed)
{
  const u64_t max_block = 1ul << (A1_NBITS - (J->inner_bits + A1_LANE_BITS));
  u64_t next_block = first_block,n_done = 0ul,best_x = ~0ul;
  int found = 0;
  double t0 = wall_seconds(),last_report = t0;

# pragma omp parallel num_threads(n_threads)
  {
    u64_t hits[64];

    while(__atomic_load_n(&found,__ATOMIC_RELAXED) == 0)
    {
      u64_t block = __atomic_fetch_add(&next_block,1ul,__ATOMIC_RELAXED);
      int n_hits;
      double now = wall_seconds();

      if(block >= max_block || (time_limit > 0.0 && now - t0 >= time_limit))
        break;
      n_hits = engine->fn(J,block,hits,64);
      (void)__atomic_fetch_add(&n_done,1ul,__ATOMIC_RELAXED);
      if(time_limit <= 0.0 && n_hits > 0)
      {
#       pragma omp critical(a1_found)
        {
          for(int i = 0;i < n_hits;i++)
            if(hits[i] < best_x)
              best_x = hits[i];
          found = 1;
        }
      }
      if(time_limit <= 0.0 && now - last_report >= 10.0)
      {
#       pragma omp critical(a1_report)
        if(now - last_report >= 10.0)
        {
          last_report = now;
          fprintf(stderr,"  [%6.1f s] %lu blocks done, %.1f million chunk updates per second\n",now - t0,(unsigned long)n_done,
                  1.0e-6 * (double)n_done * (double)(1ul << (J->inner_bits + A1_LANE_BITS)) * (double)J->n_chunks / (now - t0));
        }
      }
    }
  }
  *elapsed = wall_seconds() - t0;
  *blocks_done = n_done;
  *x_found = best_x;
  return found;
}


//
// verification of a file: print its SHA1 secure hash and the number of trailing zero bits
//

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

static int check_file(const char *name)
{
  u08_t *data;
  size_t size;
  u32_t hash[5];
  char s[48];

  if(a1_read_file(name,&data,&size) != 0)
    return -1;
  a1_sha1(data,size,hash);
  a1_hash_to_string(hash,s);
  printf("%s  %s  (%d trailing zero bits)  %s\n",s,(trailing_zero_bits(hash) >= 32) ? "OK  " : "FAIL",trailing_zero_bits(hash),name);
  free((void *)data);
  return (trailing_zero_bits(hash) >= 32) ? 0 : 1;
}


//
// search command
//

static int do_search(const a1_engine_t *engine,const char *input,const char *output,int n_threads,u64_t first_block)
{
  a1_job_t J;
  u64_t x,blocks_done;
  double elapsed;
  u32_t hash[5];
  char s[48];

  if(a1_job_from_file(&J,input) != 0)
    return 1;
  fprintf(stderr,"%s: %s file, %lu bytes after the insertion, %d SHA1 chunk%s per attempt, engine %s, %d thread%s\n",input,J.type_name,(unsigned long)J.file_size,J.n_chunks,(J.n_chunks == 1) ? "" : "s",engine->name,n_threads,(n_threads == 1) ? "" : "s");
  if(!run_search(&J,engine,n_threads,first_block,0.0,&x,&blocks_done,&elapsed))
  {
    fprintf(stderr,"no hit found (the entire search space was searched?)\n");
    return 1;
  }
  a1_apply(&J,x);
  a1_sha1(J.file,J.file_size,hash);
  a1_hash_to_string(hash,s);
  fprintf(stderr,"hit for x = %lu (0x%010lx) after %lu blocks, %.2f s, %.2f million chunk updates per second\n",(unsigned long)x,(unsigned long)x,(unsigned long)blocks_done,elapsed,
          1.0e-6 * (double)blocks_done * (double)(1ul << (J.inner_bits + A1_LANE_BITS)) * (double)J.n_chunks / elapsed);
  if((hash[4] & A1_ZMASK) != 0u)
  {
    fprintf(stderr,"internal error: the hash of the modified file is %s\n",s);
    return 1;
  }
  if(a1_write_file(output,J.file,J.file_size) != 0)
    return 1;
  printf("%s  %s  (%d trailing zero bits)\n",s,output,trailing_zero_bits(hash));
  return 0;
}


//
// bench command: how many SHA1 chunk updates in the given time?
//

static int do_bench(const a1_engine_t *engine,const char *input,double seconds,int n_threads)
{
  a1_job_t J;
  u64_t x,blocks_done;
  double elapsed,updates;

  if(a1_job_from_file(&J,input) != 0)
    return 1;
  (void)run_search(&J,engine,n_threads,1000ul,seconds,&x,&blocks_done,&elapsed);
  updates = (double)blocks_done * (double)(1ul << (J.inner_bits + A1_LANE_BITS)) * (double)J.n_chunks;
  printf("bench %-7s %-3s threads=%d chunks/attempt=%d  %lu blocks, %.2f s: %.0f chunk updates (%.2f million per second, %.4g per minute)\n",engine->name,J.type_name,n_threads,J.n_chunks,
         (unsigned long)blocks_done,elapsed,updates,1.0e-6 * updates / elapsed,60.0 * updates / elapsed);
  return 0;
}


//
// selftest command: all the engines must find exactly the same hits as the reference engine
// (it requires a small number of zero bits, otherwise there would be no hits to compare)
//

static int cmp_u64(const void *a,const void *b)
{
  u64_t x = *(const u64_t *)a,y = *(const u64_t *)b;

  return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static int selftest_job(a1_job_t *J,const char *label)
{
  static u64_t ref_hits[1 << 16],hits[1 << 16];
  int failures = 0;

  J->inner_bits = 10; // 16 * 1024 attempts per block
  for(u64_t block = 0ul;block < 3ul;block++)
  {
    int n_ref = a1_search_ref(J,block,ref_hits,1 << 16);
    qsort((void *)ref_hits,(size_t)n_ref,sizeof(u64_t),cmp_u64);
    // the reference hits are real hits?
    for(int i = 0;i < n_ref;i += (n_ref > 20) ? n_ref / 20 : 1)
    {
      u32_t hash[5];
      a1_apply(J,ref_hits[i]);
      a1_sha1(J->file,J->file_size,hash);
      if((hash[4] & A1_ZMASK) != 0u)
      {
        printf("  %s: block %lu: reference hit x=%lu is not a real hit\n",label,(unsigned long)block,(unsigned long)ref_hits[i]);
        failures++;
      }
    }
    a1_apply(J,0ul);
    for(const a1_engine_t *e = &a1_engines[0];e->name != NULL;e++)
    {
      int n = e->fn(J,block,hits,1 << 16);
      qsort((void *)hits,(size_t)n,sizeof(u64_t),cmp_u64);
      if(n != n_ref || memcmp((const void *)hits,(const void *)ref_hits,(size_t)n * sizeof(u64_t)) != 0)
      {
        printf("  %s: block %lu: engine %-7s FAILED (%d hits, reference %d hits)\n",label,(unsigned long)block,e->name,n,n_ref);
        failures++;
      }
      else
        printf("  %s: block %lu: engine %-7s ok (%d hits)\n",label,(unsigned long)block,e->name,n);
    }
  }
  return failures;
}

// synthetic PPM files, to test the case of several chunks depending on x
static int selftest_ppm(int extra_bytes,const char *label)
{
  a1_job_t J;
  const int w = 100;
  int h = 100,hdr;
  u08_t *buf;
  size_t n;
  char header[32];

  hdr = (int)snprintf(header,sizeof(header),"P6\n%d %d\n255\n",w,h);
  n = (size_t)hdr + 3u * (size_t)w * (size_t)h;
  // adjust the size of the image so that the file size modulo 64 is extra_bytes
  while((int)(n % 64u) != extra_bytes)
  {
    h++;
    hdr = (int)snprintf(header,sizeof(header),"P6\n%d %d\n255\n",w,h);
    n = (size_t)hdr + 3u * (size_t)w * (size_t)h;
  }
  buf = (u08_t *)malloc(n + 1u);
  memcpy((void *)buf,(const void *)header,(size_t)hdr);
  for(size_t i = (size_t)hdr;i < n;i++)
    buf[i] = random_byte();
  buf[n] = 0u;
  if(a1_job_create(&J,A1_PPM,buf,n) != 0)
    return 1;
  printf("%s: %zu bytes, %d chunk(s) depend on x\n",label,n,J.n_chunks);
  free((void *)buf);
  return selftest_job(&J,label);
}

static int do_selftest(int n_files,char **files)
{
  int failures = 0;

  if(A1_ZMASK == 0xFFFFFFFFu)
  {
    fprintf(stderr,"selftest needs a build with a small A1_ZMASK (make aad_a1_test)\n");
    return 1;
  }
  for(int i = 0;i < n_files;i++)
  {
    a1_job_t J;
    if(a1_job_from_file(&J,files[i]) != 0)
      return 1;
    printf("%s: %s, %d chunk(s) depend on x\n",files[i],J.type_name,J.n_chunks);
    failures += selftest_job(&J,J.type_name);
  }
  failures += selftest_ppm(5,"synthetic ppm (5 bytes in the last chunk)");
  failures += selftest_ppm(60,"synthetic ppm (60 bytes in the last chunk)");
  failures += selftest_ppm(48,"synthetic ppm (48 bytes in the last chunk)");
  printf("%s\n",(failures == 0) ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
  return (failures == 0) ? 0 : 1;
}


//
// main program
//

static void usage(void)
{
  fprintf(stderr,"usage: aad_a1 search <engine> <input> <output> [-j threads] [-s first_block]\n"
                 "       aad_a1 bench <engine> <input> [-t seconds] [-j threads]\n"
                 "       aad_a1 check <file> ...\n"
                 "       aad_a1 selftest <input> ...\n"
                 "       aad_a1 serve <port> <input> <output>\n"
                 "       aad_a1 client <host> <port> <engine> [-j threads]\n"
                 "       aad_a1 info\n");
}

int main(int argc,char **argv)
{
  int n_threads = 1;
  u64_t first_block = 0ul;
  double seconds = 60.0;
  const a1_engine_t *engine;

  // options
  for(int i = 1;i < argc;i++)
    if(i + 1 < argc && strcmp(argv[i],"-j") == 0)
    {
      n_threads = atoi(argv[i + 1]);
      memmove((void *)&argv[i],(const void *)&argv[i + 2],(size_t)(argc - i - 2) * sizeof(char *));
      argc -= 2;
      i--;
    }
    else if(i + 1 < argc && strcmp(argv[i],"-s") == 0)
    {
      first_block = (u64_t)strtoul(argv[i + 1],NULL,10);
      memmove((void *)&argv[i],(const void *)&argv[i + 2],(size_t)(argc - i - 2) * sizeof(char *));
      argc -= 2;
      i--;
    }
    else if(i + 1 < argc && strcmp(argv[i],"-t") == 0)
    {
      seconds = atof(argv[i + 1]);
      memmove((void *)&argv[i],(const void *)&argv[i + 2],(size_t)(argc - i - 2) * sizeof(char *));
      argc -= 2;
      i--;
    }
  if(n_threads < 1)
    n_threads = 1;
  if(argc < 2)
  {
    usage();
    return 1;
  }
  if(strcmp(argv[1],"info") == 0)
  {
    printf("zero mask: 0x%08x\nengines:\n",(unsigned int)A1_ZMASK);
    for(const a1_engine_t *e = &a1_engines[0];e->name != NULL;e++)
      printf("  %-7s %s\n",e->name,e->description);
#ifdef _OPENMP
    printf("OpenMP: yes (%d threads by default)\n",omp_get_max_threads());
#else
    printf("OpenMP: no\n");
#endif
    return 0;
  }
  if(strcmp(argv[1],"check") == 0)
  {
    int r = 0;
    for(int i = 2;i < argc;i++)
      r |= check_file(argv[i]);
    return r;
  }
  if(strcmp(argv[1],"selftest") == 0)
    return do_selftest(argc - 2,&argv[2]);
  if(strcmp(argv[1],"search") == 0 && argc == 5)
  {
    engine = a1_find_engine(argv[2]);
    if(engine == NULL)
    {
      fprintf(stderr,"unknown or unsupported engine %s\n",argv[2]);
      return 1;
    }
    return do_search(engine,argv[3],argv[4],n_threads,first_block);
  }
  if(strcmp(argv[1],"bench") == 0 && argc == 4)
  {
    engine = a1_find_engine(argv[2]);
    if(engine == NULL)
    {
      fprintf(stderr,"unknown or unsupported engine %s\n",argv[2]);
      return 1;
    }
    return do_bench(engine,argv[3],seconds,n_threads);
  }
  if(strcmp(argv[1],"serve") == 0 && argc == 5)
    return a1_serve(atoi(argv[2]),argv[3],argv[4]);
  if(strcmp(argv[1],"client") == 0 && argc == 5)
  {
    engine = a1_find_engine(argv[4]);
    if(engine == NULL)
    {
      fprintf(stderr,"unknown or unsupported engine %s\n",argv[4]);
      return 1;
    }
    return a1_client(argv[2],atoi(argv[3]),engine,n_threads);
  }
  usage();
  return 1;
}
