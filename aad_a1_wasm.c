//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// WebAssembly version of the search (it is run by aad_a1_wasm.js, with node)
//
// This file is compiled by clang to a WebAssembly module (64-bit memory model, so that the shared code, which uses
// 64-bit "unsigned long" integers, is compiled exactly as for the other programs).  The module contains the same
// file handlers (aad_a1_job.h) and the same search loop (aad_a1_engine_body.h) as aad_a1.c, with two engines:
//   engine 0 --- scalar, one SHA1 computation at a time
//   engine 1 --- 4 interleaved SHA1 computations using the WebAssembly 128-bit SIMD instructions
// A WebAssembly module has no operating system: the JavaScript program reads the input file, copies it to the
// memory of the module, asks for blocks to be searched, and writes the modified file.  The few C library functions
// that are needed are in wasm_libc/.
//

#include <stdint.h>
#include <wasm_simd128.h>
#include "aad_data_types.h"
#include "aad_a1_engines.h"

//
// 4 lanes, WebAssembly SIMD (GCC/clang vector types, as in the AVX engine)
//

typedef int v4si __attribute__((vector_size(16))) __attribute__((aligned(16)));           // as in aad_data_types.h (AVX only there)
typedef unsigned int v4su __attribute__((vector_size(16))) __attribute__((aligned(16)));

#define A1_ENGINE_NAME   a1_search_wasm_simd
#define A1_ENGINE_ATTR
#define A1_LANES         4
#define T                v4si
#define C(c)             (v4si){ FOUR(c) }
#define ROTATE(x,n)      (((x) << (n)) | (v4si)((v4su)(x) >> (32 - (n))))
#define CHUNK_DATA(idx)  cwp[idx]
#define HASH(idx)        hp[idx]
#define A1_HIT_MASK(tot) wasm_i32x4_bitmask((v128_t)(((tot) & (v4si){ FOUR((int)A1_ZMASK) }) == (v4si){ 0,0,0,0 }))
#include "aad_a1_engine_body.h"

//
// functions called by the JavaScript program
//

#define EXPORT(name)  __attribute__((export_name(#name)))

static a1_job_t job;
static u64_t hits[64];

EXPORT(a1w_alloc)  u08_t *a1w_alloc(u64_t n) { return (u08_t *)malloc((size_t)n); }

// type: 0 pdf, 1 png, 2 ppm, 3 jpg;  returns 0 if the file can be handled
EXPORT(a1w_create) int a1w_create(int type,const u08_t *in,u64_t n) { return a1_job_create(&job,(a1_type_t)type,in,(size_t)n); }

EXPORT(a1w_n_chunks)   int a1w_n_chunks(void)   { return job.n_chunks; }
EXPORT(a1w_block_bits) int a1w_block_bits(void) { return job.inner_bits + A1_LANE_BITS; }
EXPORT(a1w_zmask)      u32_t a1w_zmask(void)    { return A1_ZMASK; }

// search one block; returns the number of hits
EXPORT(a1w_block) int a1w_block(int engine,u64_t block) { return (engine == 0) ? a1_search_scalar(&job,block,hits,64) : a1_search_wasm_simd(&job,block,hits,64); }
EXPORT(a1w_hit)   u64_t a1w_hit(int i) { return hits[i]; }

// the modified file for a given x
EXPORT(a1w_apply) u08_t *a1w_apply(u64_t x) { a1_apply(&job,x); return job.file; }
EXPORT(a1w_size)  u64_t a1w_size(void) { return (u64_t)job.file_size; }
