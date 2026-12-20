//
// A fake CUDA driver API (only the functions used by aad_cuda_utilities.h): the "device memory" is host memory and
// cuLaunchKernel() executes the kernel (compiled for the CPU, see aad_a1_cuda_emul.h) thread by thread
//
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "cuda.h"

typedef unsigned int u32;
extern struct { unsigned int x,y,z; } threadIdx,blockIdx,blockDim;
typedef void (*kernel_fn)(u32 *,const u32 *,u32,u32);
extern void sha1_search_1(u32 *,const u32 *,u32,u32);
extern void sha1_search_2(u32 *,const u32 *,u32,u32);
extern void sha1_search_3(u32 *,const u32 *,u32,u32);

CUresult cuInit(unsigned int flags) { (void)flags; return CUDA_SUCCESS; }
CUresult cuDeviceGet(CUdevice *device,int ordinal) { *device = ordinal; return (ordinal == 0) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE; }
CUresult cuDeviceGetName(char *name,int len,CUdevice dev) { (void)dev; strncpy(name,"CPU emulation of the CUDA kernel (no GPU)",(size_t)len); name[len - 1] = '\0'; return CUDA_SUCCESS; }
CUresult cuCtxCreate(CUcontext *pctx,unsigned int flags,CUdevice dev) { (void)flags; (void)dev; *pctx = (CUcontext)1; return CUDA_SUCCESS; }
CUresult cuCtxSetCacheConfig(int config) { (void)config; return CUDA_SUCCESS; }
CUresult cuCtxDestroy(CUcontext ctx) { (void)ctx; return CUDA_SUCCESS; }
CUresult cuModuleLoad(CUmodule *module,const char *fname) { (void)fname; *module = (CUmodule)1; return CUDA_SUCCESS; }
CUresult cuModuleUnload(CUmodule module) { (void)module; return CUDA_SUCCESS; }
CUresult cuModuleGetFunction(CUfunction *hfunc,CUmodule hmod,const char *name)
{
  (void)hmod;
  if(strcmp(name,"sha1_search_1") == 0) *hfunc = (CUfunction)sha1_search_1;
  else if(strcmp(name,"sha1_search_2") == 0) *hfunc = (CUfunction)sha1_search_2;
  else if(strcmp(name,"sha1_search_3") == 0) *hfunc = (CUfunction)sha1_search_3;
  else return CUDA_ERROR_NOT_FOUND;
  return CUDA_SUCCESS;
}
CUresult cuStreamCreate(CUstream *phStream,unsigned int flags) { (void)flags; *phStream = (CUstream)1; return CUDA_SUCCESS; }
CUresult cuStreamDestroy(CUstream hStream) { (void)hStream; return CUDA_SUCCESS; }
CUresult cuStreamSynchronize(CUstream hStream) { (void)hStream; return CUDA_SUCCESS; }
CUresult cuMemAllocHost(void **pp,size_t bytesize) { *pp = malloc(bytesize); return (*pp != NULL) ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY; }
CUresult cuMemFreeHost(void *p) { free(p); return CUDA_SUCCESS; }
CUresult cuMemAlloc(CUdeviceptr *dptr,size_t bytesize) { void *p = malloc(bytesize); *dptr = (CUdeviceptr)(uintptr_t)p; return (p != NULL) ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY; }
CUresult cuMemFree(CUdeviceptr dptr) { free((void *)(uintptr_t)dptr); return CUDA_SUCCESS; }
CUresult cuMemcpyHtoD(CUdeviceptr dst,const void *src,size_t n) { memcpy((void *)(uintptr_t)dst,src,n); return CUDA_SUCCESS; }
CUresult cuMemcpyDtoH(void *dst,CUdeviceptr src,size_t n) { memcpy(dst,(const void *)(uintptr_t)src,n); return CUDA_SUCCESS; }

CUresult cuLaunchKernel(CUfunction f,unsigned int gx,unsigned int gy,unsigned int gz,unsigned int bx,unsigned int by,unsigned int bz,unsigned int shared,CUstream stream,void **args,void **extra)
{
  kernel_fn fn = (kernel_fn)f;
  u32 *storage = (u32 *)(uintptr_t)*(CUdeviceptr *)args[0];
  const u32 *job = (const u32 *)(uintptr_t)*(CUdeviceptr *)args[1];
  u32 lo = *(u32 *)args[2],hi = *(u32 *)args[3];

  (void)gy; (void)gz; (void)by; (void)bz; (void)shared; (void)stream; (void)extra;
  blockDim.x = bx;
  for(unsigned int b = 0;b < gx;b++)
    for(unsigned int t = 0;t < bx;t++)
    {
      blockIdx.x = b;
      threadIdx.x = t;
      fn(storage,job,lo,hi);
    }
  return CUDA_SUCCESS;
}
