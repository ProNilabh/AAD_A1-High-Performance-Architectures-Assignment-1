//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// OpenCL version of the search (host code; the kernel is in aad_a1_opencl_kernel.cl, compiled when the program runs)
//
//   aad_a1_opencl list
//   aad_a1_opencl search <input file> <output file> [-p platform] [-d device] [-n work_items] [-i inner_bits]
//   aad_a1_opencl bench  <input file> [-t seconds] [-p platform] [-d device] [-n work_items] [-i inner_bits]
//
// It does the same as the CUDA program (aad_a1_cuda.c): each launch uses work_items work-items, each one searching
// 2^inner_bits values of x, and the only data copied back from the device is the 4 KiB storage area.  OpenCL also
// runs on processors (for example with the PoCL driver), so this program does not need a graphics card.
// The default number of work-items is 2^19 on a GPU (as in the CUDA program) and 2^16 on other devices.
//

#define _GNU_SOURCE
#define CL_TARGET_OPENCL_VERSION 120
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <CL/cl.h>
#include "aad_data_types.h"
#include "aad_a1_sha1.h"
#include "aad_a1_job.h"
#include "aad_a1_cuda_host.h" // the job data has the same layout as in the CUDA program

#define CHECK(e,what)  do { if((e) != CL_SUCCESS) { fprintf(stderr,"OpenCL error %d (%s)\n",(int)(e),what); exit(1); } } while(0)

static double wall_seconds(void)
{
  struct timespec ts;

  (void)clock_gettime(CLOCK_MONOTONIC,&ts);
  return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static void list_devices(void)
{
  cl_platform_id platforms[8];
  cl_device_id devices[8];
  cl_uint n_platforms = 0,n_devices;
  char name[256];

  (void)clGetPlatformIDs(8,platforms,&n_platforms);
  if(n_platforms == 0)
    printf("no OpenCL platforms found\n");
  for(cl_uint p = 0;p < n_platforms && p < 8;p++)
  {
    (void)clGetPlatformInfo(platforms[p],CL_PLATFORM_NAME,sizeof(name),name,NULL);
    printf("platform %u: %s\n",(unsigned int)p,name);
    n_devices = 0;
    (void)clGetDeviceIDs(platforms[p],CL_DEVICE_TYPE_ALL,8,devices,&n_devices);
    for(cl_uint d = 0;d < n_devices && d < 8;d++)
    {
      (void)clGetDeviceInfo(devices[d],CL_DEVICE_NAME,sizeof(name),name,NULL);
      printf("  device %u: %s\n",(unsigned int)d,name);
    }
  }
}

static int run(const char *input,const char *output,double seconds,int platform,int device,u64_t n_items,int inner_bits)
{
  static u32_t job_data[A1C_WORDS],storage_area[A1C_STORAGE_WORDS];
  a1_job_t J;
  cl_platform_id platforms[8];
  cl_device_id devices[8];
  cl_uint n_platforms = 0,n_devices = 0;
  cl_device_type type;
  cl_context context;
  cl_command_queue queue;
  cl_program program;
  cl_kernel kernel;
  cl_mem storage_mem,job_mem;
  cl_int e;
  char device_name[256],options[128],*source;
  size_t source_size,global_size;
  u64_t n_launches,launch,done = 0ul;
  double t0,elapsed;
  FILE *fp;

  if(a1_job_from_file(&J,input) != 0)
    return 1;
  if(inner_bits < 1 || inner_bits > 24)
  {
    fprintf(stderr,"bad number of inner bits\n");
    return 1;
  }
  // the device
  e = clGetPlatformIDs(8,platforms,&n_platforms);
  if(e != CL_SUCCESS || platform < 0 || (cl_uint)platform >= n_platforms)
  {
    fprintf(stderr,"OpenCL platform %d not found (try: aad_a1_opencl list)\n",platform);
    return 1;
  }
  e = clGetDeviceIDs(platforms[platform],CL_DEVICE_TYPE_ALL,8,devices,&n_devices);
  if(e != CL_SUCCESS || device < 0 || (cl_uint)device >= n_devices)
  {
    fprintf(stderr,"OpenCL device %d not found (try: aad_a1_opencl list)\n",device);
    return 1;
  }
  CHECK(clGetDeviceInfo(devices[device],CL_DEVICE_NAME,sizeof(device_name),device_name,NULL),"device name");
  CHECK(clGetDeviceInfo(devices[device],CL_DEVICE_TYPE,sizeof(type),&type,NULL),"device type");
  if(n_items == 0ul)
    n_items = ((type & CL_DEVICE_TYPE_GPU) != 0) ? (1ul << 19) : (1ul << 16);
  n_launches = (1ul << (A1_NBITS - inner_bits)) / n_items; // the search space is 2^40
  // the kernel (compiled now, for the number of chunks of this job)
  fp = fopen("aad_a1_opencl_kernel.cl","rb");
  if(fp == NULL)
  {
    fprintf(stderr,"unable to open aad_a1_opencl_kernel.cl (run the program in the directory of the source code)\n");
    return 1;
  }
  source = (char *)malloc((size_t)65536);
  source_size = fread((void *)source,(size_t)1,(size_t)65535,fp);
  source[source_size] = '\0';
  fclose(fp);
  context = clCreateContext(NULL,1,&devices[device],NULL,NULL,&e);
  CHECK(e,"clCreateContext");
  queue = clCreateCommandQueue(context,devices[device],0,&e);
  CHECK(e,"clCreateCommandQueue");
  program = clCreateProgramWithSource(context,1,(const char **)&source,&source_size,&e);
  CHECK(e,"clCreateProgramWithSource");
  snprintf(options,sizeof(options),"-I. -DNC=%d -DA1_ZMASK=0x%08Xu",J.n_chunks,(unsigned int)A1_ZMASK);
  e = clBuildProgram(program,1,&devices[device],options,NULL,NULL);
  if(e != CL_SUCCESS)
  {
    static char build_log[16384];

    (void)clGetProgramBuildInfo(program,devices[device],CL_PROGRAM_BUILD_LOG,sizeof(build_log) - 1,build_log,NULL);
    fprintf(stderr,"the OpenCL kernel does not compile (error %d):\n%s\n",(int)e,build_log);
    return 1;
  }
  kernel = clCreateKernel(program,"sha1_search",&e);
  CHECK(e,"clCreateKernel");
  // the storage area and the job data (copied to the device only once)
  a1c_make_job_data(&J,inner_bits,job_data);
  storage_mem = clCreateBuffer(context,CL_MEM_READ_WRITE,sizeof(storage_area),NULL,&e);
  CHECK(e,"clCreateBuffer");
  job_mem = clCreateBuffer(context,CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,sizeof(job_data),(void *)job_data,&e);
  CHECK(e,"clCreateBuffer");
  CHECK(clSetKernelArg(kernel,0,sizeof(cl_mem),(void *)&storage_mem),"argument 0");
  CHECK(clSetKernelArg(kernel,1,sizeof(cl_mem),(void *)&job_mem),"argument 1");
  printf("OpenCL code running on %s\n",device_name);
  printf("%s: %s file, %d SHA1 chunk%s per attempt, %lu work-items per launch, 2^%d values of x per work-item\n",input,J.type_name,J.n_chunks,(J.n_chunks == 1) ? "" : "s",(unsigned long)n_items,inner_bits);
  global_size = (size_t)n_items;
  t0 = wall_seconds();
  for(launch = 0ul;launch < n_launches;launch++)
  {
    u64_t x_hi = launch * n_items;
    cl_uint x_hi_lo = (cl_uint)x_hi,x_hi_hi = (cl_uint)(x_hi >> 32);

    storage_area[0] = 1u; // first free word
    CHECK(clEnqueueWriteBuffer(queue,storage_mem,CL_TRUE,0,sizeof(u32_t),(void *)storage_area,0,NULL,NULL),"write");
    CHECK(clSetKernelArg(kernel,2,sizeof(cl_uint),(void *)&x_hi_lo),"argument 2");
    CHECK(clSetKernelArg(kernel,3,sizeof(cl_uint),(void *)&x_hi_hi),"argument 3");
    CHECK(clEnqueueNDRangeKernel(queue,kernel,1,NULL,&global_size,NULL,0,NULL,NULL),"launch");
    CHECK(clEnqueueReadBuffer(queue,storage_mem,CL_TRUE,0,sizeof(storage_area),(void *)storage_area,0,NULL,NULL),"read");
    done++;
    elapsed = wall_seconds() - t0;
    if(seconds > 0.0)
    { // benchmark
      if(elapsed >= seconds)
        break;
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
             1.0e-6 * (double)done * (double)n_items * (double)(1ul << inner_bits) * (double)J.n_chunks / elapsed);
      if((hash[4] & A1_ZMASK) != 0u)
      {
        fprintf(stderr,"the hit is not a real hit (hash %s)\n",s);
        return 1;
      }
      if(a1_write_file(output,J.file,J.file_size) != 0)
        return 1;
      printf("%s  %s\n",s,output);
      return 0;
    }
  }
  elapsed = wall_seconds() - t0;
  if(seconds > 0.0)
  {
    double updates = (double)done * (double)n_items * (double)(1ul << inner_bits) * (double)J.n_chunks;

    printf("bench opencl  %-3s %s: %lu launches, %.2f s: %.0f chunk updates (%.2f million per second, %.4g per minute)\n",J.type_name,device_name,(unsigned long)done,elapsed,updates,1.0e-6 * updates / elapsed,60.0 * updates / elapsed);
    return 0;
  }
  fprintf(stderr,"no hit found\n");
  return 1;
}

int main(int argc,char **argv)
{
  int platform = 0,device = 0,inner_bits = 12;
  u64_t n_items = 0ul;
  double seconds = 60.0;
  const char *args[4];
  int n_args = 0;

  for(int i = 1;i < argc;i++)
    if(i + 1 < argc && strcmp(argv[i],"-p") == 0)
      platform = atoi(argv[++i]);
    else if(i + 1 < argc && strcmp(argv[i],"-d") == 0)
      device = atoi(argv[++i]);
    else if(i + 1 < argc && strcmp(argv[i],"-n") == 0)
      n_items = (u64_t)strtoul(argv[++i],NULL,10);
    else if(i + 1 < argc && strcmp(argv[i],"-i") == 0)
      inner_bits = atoi(argv[++i]);
    else if(i + 1 < argc && strcmp(argv[i],"-t") == 0)
      seconds = atof(argv[++i]);
    else if(n_args < 4)
      args[n_args++] = argv[i];
  if(n_args == 1 && strcmp(args[0],"list") == 0)
  {
    list_devices();
    return 0;
  }
  if(n_args == 3 && strcmp(args[0],"search") == 0)
    return run(args[1],args[2],0.0,platform,device,n_items,inner_bits);
  if(n_args == 2 && strcmp(args[0],"bench") == 0)
    return run(args[1],NULL,seconds,platform,device,n_items,inner_bits);
  fprintf(stderr,"usage: aad_a1_opencl list\n"
                 "       aad_a1_opencl search <input> <output> [-p platform] [-d device] [-n work_items] [-i inner_bits]\n"
                 "       aad_a1_opencl bench <input> [-t seconds] [-p platform] [-d device] [-n work_items] [-i inner_bits]\n");
  return 1;
}
