//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// Compatibility with CUDA 13
//
// In CUDA 13 the driver API function cuCtxCreate() has a new second argument (the context creation parameters;
// NULL asks for the defaults, i.e., for the behaviour of the older versions).  The file aad_cuda_utilities.h,
// provided with the assignment and used here unchanged, calls it with the three arguments of CUDA 12 and older,
// so with CUDA 13 it does not compile.  This file, which must be included before aad_cuda_utilities.h, makes
// that call work with both versions.  With CUDA 12 and older it does nothing.
//

#ifndef AAD_A1_CUDA_COMPAT
#define AAD_A1_CUDA_COMPAT

#include <stddef.h>
#include <cuda.h>

#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
# undef cuCtxCreate
# define cuCtxCreate(pctx,flags,dev)  cuCtxCreate_v4(pctx,NULL,flags,dev)
#endif

#endif
