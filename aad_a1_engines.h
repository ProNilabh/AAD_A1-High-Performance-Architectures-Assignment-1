//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// The search engines (CPU): each one searches one block of 2^24 values of x
//
//   a1_search_ref      --- slow reference (used only by the self-tests)
//   a1_search_scalar   --- one SHA1 computation at a time, no SIMD instructions
//   a1_search_avx      --- 4 interleaved SHA1 computations (AVX, 128 bits)
//   a1_search_avx2     --- 8 interleaved SHA1 computations (AVX2, 256 bits)
//   a1_search_avx512f  --- 16 interleaved SHA1 computations (AVX512F, 512 bits)
//   a1_search_shani    --- one SHA1 computation at a time, using the Intel SHA extensions
//
// all have the same interface (see aad_a1_engine_body.h)
//
// the program is compiled with -march=native; on a processor with AVX512 the compiler would then use AVX512
// instructions (vpternlogd, vprold on 128 and 256 bit registers) inside the AVX and AVX2 engines, and their
// measurements would not be those of AVX and AVX2 code; A1_ENGINE_ATTR restricts each of these two engines to
// the instruction set it is named after (on a processor without AVX512 it changes nothing)
//

#ifndef AAD_A1_ENGINES
#define AAD_A1_ENGINES

#include <stdint.h>
#if defined(__x86_64__)
# include <immintrin.h>
#endif
#include "aad_a1_sha1.h"
#include "aad_a1_job.h"

typedef int (*a1_engine_fn_t)(const a1_job_t *J,u64_t block,u64_t *hits,int max_hits);

//
// reference engine (no tricks at all: SHA1 of the last chunks for each value of x)
//

__attribute__((unused))
static int a1_search_ref(const a1_job_t *J,u64_t block,u64_t *hits,int max_hits)
{
  int n_hits = 0;

  for(u64_t i = 0;i < (1ul << (J->inner_bits + A1_LANE_BITS));i++)
  {
    u64_t x = (block << (J->inner_bits + A1_LANE_BITS)) | i;
    u32_t cfg[A1_MAX_CHUNKS][16],hash[5];
    a1_config(J,x,cfg);
    for(int k = 0;k < 5;k++)
      hash[k] = J->H[k];
    for(int c = 0;c < J->n_chunks;c++)
      sha1_update(cfg[c],hash);
    if((hash[4] & A1_ZMASK) == 0u && n_hits < max_hits)
      hits[n_hits++] = x;
  }
  return n_hits;
}

//
// scalar engine
//

#define A1_ENGINE_NAME   a1_search_scalar
#define A1_ENGINE_ATTR
#define A1_LANES         1
#define T                u32_t
#define C(c)             (c)
#define ROTATE(x,n)      (((x) << (n)) | ((x) >> (32 - (n))))
#define CHUNK_DATA(idx)  cwp[idx]
#define HASH(idx)        hp[idx]
#define A1_HIT_MASK(tot) ((((tot) & A1_ZMASK) == 0u) ? 1u : 0u)
#include "aad_a1_engine_body.h"
#undef A1_ENGINE_NAME
#undef A1_ENGINE_ATTR
#undef A1_LANES
#undef T
#undef C
#undef ROTATE
#undef CHUNK_DATA
#undef HASH
#undef A1_HIT_MASK

//
// AVX (4 lanes)
//

#if defined(__AVX__)
# define A1_ENGINE_NAME   a1_search_avx
# define A1_ENGINE_ATTR   __attribute__((target("no-avx2")))     // AVX only (this also turns AVX512 off)
# define A1_LANES         4
# define T                v4si
# define C(c)             (v4si){ FOUR(c) }
# define ROTATE(x,n)      (__builtin_ia32_pslldi128(x,n) | __builtin_ia32_psrldi128(x,32 - (n)))
# define CHUNK_DATA(idx)  cwp[idx]
# define HASH(idx)        hp[idx]
# define A1_HIT_MASK(tot) __builtin_ia32_movmskps((__v4sf)(((tot) & (v4si){ FOUR((int)A1_ZMASK) }) == (v4si){ 0,0,0,0 }))
# include "aad_a1_engine_body.h"
# undef A1_ENGINE_NAME
# undef A1_ENGINE_ATTR
# undef A1_LANES
# undef T
# undef C
# undef ROTATE
# undef CHUNK_DATA
# undef HASH
# undef A1_HIT_MASK
#endif

//
// AVX2 (8 lanes)
//

#if defined(__AVX2__)
# define A1_ENGINE_NAME   a1_search_avx2
# define A1_ENGINE_ATTR   __attribute__((target("no-avx512f")))  // AVX2 only
# define A1_LANES         8
# define T                v8si
# define C(c)             (v8si){ FOUR(c),FOUR(c) }
# define ROTATE(x,n)      (__builtin_ia32_pslldi256(x,n) | __builtin_ia32_psrldi256(x,32 - (n)))
# define CHUNK_DATA(idx)  cwp[idx]
# define HASH(idx)        hp[idx]
# define A1_HIT_MASK(tot) __builtin_ia32_movmskps256((__v8sf)(((tot) & (v8si){ FOUR((int)A1_ZMASK),FOUR((int)A1_ZMASK) }) == (v8si){ 0,0,0,0,0,0,0,0 }))
# include "aad_a1_engine_body.h"
# undef A1_ENGINE_NAME
# undef A1_ENGINE_ATTR
# undef A1_LANES
# undef T
# undef C
# undef ROTATE
# undef CHUNK_DATA
# undef HASH
# undef A1_HIT_MASK
#endif

//
// AVX512F (16 lanes)
//

#if defined(__AVX512F__)
# define A1_ENGINE_NAME   a1_search_avx512f
# define A1_ENGINE_ATTR
# define A1_LANES         16
# define T                v16si
# define C(c)             (v16si){ FOUR(c),FOUR(c),FOUR(c),FOUR(c) }
# define ROTATE(x,n)      __builtin_ia32_prold512_mask(x,n,x,0xFFFF)
# define CHUNK_DATA(idx)  cwp[idx]
# define HASH(idx)        hp[idx]
# define A1_HIT_MASK(tot) _mm512_testn_epi32_mask((__m512i)(tot),_mm512_set1_epi32((int)A1_ZMASK))
# include "aad_a1_engine_body.h"
# undef A1_ENGINE_NAME
# undef A1_ENGINE_ATTR
# undef A1_LANES
# undef T
# undef C
# undef ROTATE
# undef CHUNK_DATA
# undef HASH
# undef A1_HIT_MASK
#endif

//
// Intel SHA extensions (one lane)
//
// sha1rnds4 does four rounds; sha1nexte, sha1msg1 and sha1msg2 deal with the e register and with the data schedule
// the vector of the group g of four rounds has the data words w[4g],w[4g+1],w[4g+2],w[4g+3] (from the highest to the lowest lane)
//

#if defined(__SHA__) && defined(__SSE4_1__)

#define A1_SHANI_GROUP(g,f)                                                                                                       \
  do                                                                                                                              \
  {                                                                                                                               \
    if((g) >= 4)                                                                                                                  \
      W[g] = _mm_sha1msg2_epu32(_mm_xor_si128(_mm_sha1msg1_epu32(W[(g) - 4],W[(g) - 3]),W[(g) - 2]),W[(g) - 1]);                  \
    esum = _mm_sha1nexte_epu32(saved,W[g]);                                                                                       \
    saved = abcd;                                                                                                                 \
    abcd = _mm_sha1rnds4_epu32(abcd,esum,f);                                                                                      \
  }                                                                                                                               \
  while(0)

// if full != 0: st[0..4] = updated state; otherwise only st[4] is updated (the last four rounds are not done)
static inline __attribute__((always_inline)) void a1_shani_update(u32_t *st,const u32_t *w,const int full)
{
  __m128i W[20],abcd0,abcd,saved,esum;

  for(int g = 0;g < 4;g++)
    W[g] = _mm_set_epi32((int)w[4 * g],(int)w[4 * g + 1],(int)w[4 * g + 2],(int)w[4 * g + 3]);
  abcd0 = _mm_set_epi32((int)st[0],(int)st[1],(int)st[2],(int)st[3]);
  abcd = abcd0;
  esum = _mm_add_epi32(_mm_set_epi32((int)st[4],0,0,0),W[0]);
  saved = abcd;
  abcd = _mm_sha1rnds4_epu32(abcd,esum,0);
  A1_SHANI_GROUP( 1,0); A1_SHANI_GROUP( 2,0); A1_SHANI_GROUP( 3,0); A1_SHANI_GROUP( 4,0);
  A1_SHANI_GROUP( 5,1); A1_SHANI_GROUP( 6,1); A1_SHANI_GROUP( 7,1); A1_SHANI_GROUP( 8,1); A1_SHANI_GROUP( 9,1);
  A1_SHANI_GROUP(10,2); A1_SHANI_GROUP(11,2); A1_SHANI_GROUP(12,2); A1_SHANI_GROUP(13,2); A1_SHANI_GROUP(14,2);
  A1_SHANI_GROUP(15,3); A1_SHANI_GROUP(16,3); A1_SHANI_GROUP(17,3); A1_SHANI_GROUP(18,3);
  if(full)
  {
    __m128i e_orig = _mm_set_epi32((int)st[4],0,0,0);
    A1_SHANI_GROUP(19,3);
    esum = _mm_sha1nexte_epu32(saved,e_orig);
    abcd = _mm_add_epi32(abcd,abcd0);
    st[0] = (u32_t)_mm_extract_epi32(abcd,3);
    st[1] = (u32_t)_mm_extract_epi32(abcd,2);
    st[2] = (u32_t)_mm_extract_epi32(abcd,1);
    st[3] = (u32_t)_mm_extract_epi32(abcd,0);
    st[4] = (u32_t)_mm_extract_epi32(esum,3);
  }
  else
  { // abcd is the state before the last group of four rounds: e after round 79 is rotl30(a)
    u32_t a = (u32_t)_mm_extract_epi32(abcd,3);
    st[4] += (a << 30) | (a >> 2);
  }
}

__attribute__((unused))
static int a1_search_shani(const a1_job_t *J,u64_t block,u64_t *hits,int max_hits)
{
  const int n_chunks = J->n_chunks;
  const int inner_bits = J->inner_bits;
  const u32_t n_steps = 1u << inner_bits;
  int n_hits = 0;
  u32_t cw[A1_MAX_CHUNKS][16];

  for(int lane = 0;lane < 16;lane++)
  {
    a1_config(J,(block << (inner_bits + A1_LANE_BITS)) | ((u64_t)lane << inner_bits),cw);
    u32_t step = 0u;
    while(1)
    {
      u32_t st[5] = { J->H[0],J->H[1],J->H[2],J->H[3],J->H[4] };
      for(int ch = 0;ch < n_chunks - 1;ch++)
        a1_shani_update(st,cw[ch],1);
      a1_shani_update(st,cw[n_chunks - 1],0);
      if(__builtin_expect((st[4] & A1_ZMASK) == 0u,0) && n_hits < max_hits)
        hits[n_hits++] = (block << (inner_bits + A1_LANE_BITS)) | ((u64_t)lane << inner_bits) | (u64_t)(step ^ (step >> 1));
      step++;
      if(step == n_steps)
        break;
      const int flip = __builtin_ctz(step);
      for(int d = 0;d < J->n_delta[flip];d++)
        cw[J->delta[flip][d].chunk][J->delta[flip][d].word] ^= J->delta[flip][d].mask;
    }
  }
  return n_hits;
}

#endif


//
// list of the engines available in this build
//

typedef struct
{
  const char *name;
  a1_engine_fn_t fn;
  const char *description;
}
a1_engine_t;

static const a1_engine_t a1_engines[] =
{
  { "scalar" , a1_search_scalar  , "one SHA1 at a time, no SIMD" },
#if defined(__AVX__)
  { "avx"    , a1_search_avx     , "4 SHA1 at a time (AVX)" },
#endif
#if defined(__AVX2__)
  { "avx2"   , a1_search_avx2    , "8 SHA1 at a time (AVX2)" },
#endif
#if defined(__AVX512F__)
  { "avx512" , a1_search_avx512f , "16 SHA1 at a time (AVX512F)" },
#endif
#if defined(__SHA__) && defined(__SSE4_1__)
  { "shani"  , a1_search_shani   , "one SHA1 at a time (Intel SHA extensions)" },
#endif
  { NULL , NULL , NULL }
};

static const a1_engine_t *a1_find_engine(const char *name)
{
  for(const a1_engine_t *e = &a1_engines[0];e->name != NULL;e++)
    if(strcmp(e->name,name) == 0)
      return e;
  return NULL;
}

#endif
