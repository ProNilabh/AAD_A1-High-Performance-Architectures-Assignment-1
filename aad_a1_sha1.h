//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// SHA1 helper macros for the hash search (used by the CPU engines and by the CUDA kernel)
//
// they complement the SHA1_UPDATE macro of aad_sha1.h; the only difference is that the last four
// rounds (t = 76..79) are not needed when we are only interested in the last 32 bits of the hash:
//
//   after round t the registers hold  a = A(t),  b = A(t-1),  c = rotl30(A(t-2)),
//                                     d = rotl30(A(t-3)),  e = rotl30(A(t-4))
//   where A(t) is the value computed in round t; hence, after round 79, e = rotl30(A(75)), and the
//   last word of the hash (H4 + e) can be computed after round 75 (76 rounds instead of 80)
//
// the users of these macros must define T, C(c), ROTATE(x,n), CHUNK_DATA(idx) and HASH(idx) (see aad_sha1.h)
//

#ifndef AAD_A1_SHA1
#define AAD_A1_SHA1

#include "aad_sha1.h"

//
// the hash is accepted when (H4 & A1_ZMASK) == 0 (32 zero bits for the production build; a smaller
// number of bits is used by the test builds, so that hits are frequent)
//
#ifndef A1_ZMASK
# define A1_ZMASK 0xFFFFFFFFu
#endif

#define A1_R1A(t)  SHA1_S(SHA1_F1,t,SHA1_K1);
#define A1_R1B(t)  SHA1_D(t); SHA1_S(SHA1_F1,t,SHA1_K1);
#define A1_R2(t)   SHA1_D(t); SHA1_S(SHA1_F2,t,SHA1_K2);
#define A1_R3(t)   SHA1_D(t); SHA1_S(SHA1_F3,t,SHA1_K3);
#define A1_R4(t)   SHA1_D(t); SHA1_S(SHA1_F4,t,SHA1_K4);
#define A1_X4(R,t)   R(t) R((t) + 1) R((t) + 2) R((t) + 3)
#define A1_X16(R,t)  A1_X4(R,t) A1_X4(R,(t) + 4) A1_X4(R,(t) + 8) A1_X4(R,(t) + 12)

// declare a,b,c,d,e,w[16] and load them (state from HASH(), data from CHUNK_DATA())
#define A1_LOAD()                                                           \
  T a,b,c,d,e,w[16];                                                        \
  a = HASH(0); b = HASH(1); c = HASH(2); d = HASH(3); e = HASH(4);          \
  w[ 0] = CHUNK_DATA( 0); w[ 1] = CHUNK_DATA( 1); w[ 2] = CHUNK_DATA( 2); w[ 3] = CHUNK_DATA( 3); \
  w[ 4] = CHUNK_DATA( 4); w[ 5] = CHUNK_DATA( 5); w[ 6] = CHUNK_DATA( 6); w[ 7] = CHUNK_DATA( 7); \
  w[ 8] = CHUNK_DATA( 8); w[ 9] = CHUNK_DATA( 9); w[10] = CHUNK_DATA(10); w[11] = CHUNK_DATA(11); \
  w[12] = CHUNK_DATA(12); w[13] = CHUNK_DATA(13); w[14] = CHUNK_DATA(14); w[15] = CHUNK_DATA(15)

// rounds 0 to 75
#define A1_ROUNDS_0_75()                                                    \
  A1_X16(A1_R1A, 0) A1_X4(A1_R1B,16)                                        \
  A1_X16(A1_R2, 20) A1_X4(A1_R2, 36)                                        \
  A1_X16(A1_R3, 40) A1_X4(A1_R3, 56)                                        \
  A1_X16(A1_R4, 60)

// rounds 76 to 79 and state update (needed only for chunks that are followed by other chunks)
#define A1_ROUNDS_76_79_AND_STORE()                                         \
  A1_X4(A1_R4,76)                                                           \
  HASH(0) += a; HASH(1) += b; HASH(2) += c; HASH(3) += d; HASH(4) += e

// last word of the hash after the last chunk (to be used after A1_ROUNDS_0_75())
#define A1_FINAL_H4()  (HASH(4) + ROTATE(a,30))

#endif
