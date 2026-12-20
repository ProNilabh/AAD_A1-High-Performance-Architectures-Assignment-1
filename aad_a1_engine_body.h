//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// Body of a search engine; this file is included several times by aad_a1_engines.h, each time with
// a different definition of the macros (the C language does not have templates...)
//
// required macros:
//   A1_ENGINE_NAME   --- name of the function
//   A1_ENGINE_ATTR   --- function attributes (empty, or a restriction of the instruction set, see aad_a1_engines.h)
//   A1_LANES         --- number of SHA1 computations done in parallel (1, 4, 8 or 16)
//   T, C(c), ROTATE(x,n), CHUNK_DATA(idx), HASH(idx)   --- see aad_sha1.h  (CHUNK_DATA uses cwp[], HASH uses hp[])
//   A1_HIT_MASK(tot) --- bit mask with a one for each lane for which (tot & A1_ZMASK) == 0
//
// search block number "block": the 2^(inner_bits + 4) values of x with  x >> (inner_bits + 4) == block
//   x = block << (inner_bits + 4) | lane << inner_bits | gray_code(step)
//   (lane: 0 to 15; step: 0 to 2^inner_bits - 1; the SIMD engines process several lanes at the same time)
//
// the data of a chunk, for all lanes, is kept in the vectors cw[][]; going from step to step + 1 changes
// only one bit of x (bit number ctz(step + 1)), which changes one or two words of cw[][] (the same
// change for all lanes), so the cost of each attempt is essentially the cost of the SHA1 computation
//
// returns the number of hits found, the value of x of each one is stored in hits[]
//

A1_ENGINE_ATTR
static int A1_ENGINE_NAME(const a1_job_t *J,u64_t block,u64_t *hits,int max_hits)
{
  const int n_chunks = J->n_chunks;
  const int inner_bits = J->inner_bits;
  const u32_t n_steps = 1u << inner_bits;
  int n_hits = 0;
  T hv[5];
  T cw[A1_MAX_CHUNKS][16];
  u32_t lane_data[A1_MAX_CHUNKS][16][A1_LANES] __attribute__((aligned(64)));

  for(int i = 0;i < 5;i++)
    hv[i] = C(J->H[i]);
  for(int group = 0;group < 16 / A1_LANES;group++)
  {
    // initial data for all lanes
    for(int lane = 0;lane < A1_LANES;lane++)
    {
      u32_t cfg[A1_MAX_CHUNKS][16];
      a1_config(J,(block << (inner_bits + A1_LANE_BITS)) | ((u64_t)(group * A1_LANES + lane) << inner_bits),cfg);
      for(int ch = 0;ch < A1_MAX_CHUNKS;ch++)
        for(int i = 0;i < 16;i++)
          lane_data[ch][i][lane] = cfg[ch][i];
    }
    for(int ch = 0;ch < A1_MAX_CHUNKS;ch++)
      for(int i = 0;i < 16;i++)
        __builtin_memcpy((void *)&cw[ch][i],(const void *)&lane_data[ch][i][0],sizeof(T));
    // walk through the 2^inner_bits values of the inner bits in Gray code order
    u32_t step = 0u;
    while(1)
    {
      T tot;
      unsigned int mask;

      if(n_chunks == 1)
      { // the common case: all but the last 4 SHA1 rounds of a single chunk
        T *cwp = &cw[0][0];
        T *hp = &hv[0];
        A1_LOAD();
        A1_ROUNDS_0_75();
        tot = A1_FINAL_H4();
      }
      else
      { // several chunks depend on x
        T hs[5];
        T *cwp;
        T *hp = &hs[0];
        for(int i = 0;i < 5;i++)
          hs[i] = hv[i];
        for(int ch = 0;ch < n_chunks - 1;ch++)
        {
          cwp = &cw[ch][0];
          A1_LOAD();
          A1_ROUNDS_0_75();
          A1_ROUNDS_76_79_AND_STORE();
        }
        cwp = &cw[n_chunks - 1][0];
        A1_LOAD();
        A1_ROUNDS_0_75();
        tot = A1_FINAL_H4();
      }
      mask = (unsigned int)A1_HIT_MASK(tot);
      if(__builtin_expect(mask != 0u,0))
        for(int lane = 0;lane < A1_LANES;lane++)
          if(((mask >> lane) & 1u) != 0u && n_hits < max_hits)
            hits[n_hits++] = (block << (inner_bits + A1_LANE_BITS)) | ((u64_t)(group * A1_LANES + lane) << inner_bits) | (u64_t)(step ^ (step >> 1));
      // next value of the inner bits
      step++;
      if(step == n_steps)
        break;
      const int flip = __builtin_ctz(step);
      for(int d = 0;d < J->n_delta[flip];d++)
        cw[J->delta[flip][d].chunk][J->delta[flip][d].word] ^= (int)J->delta[flip][d].mask;
    }
  }
  return n_hits;
}
