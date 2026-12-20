//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// Layout of the job data that is copied to the CUDA device (an array of 32-bit words), shared by the
// CUDA kernel (aad_a1_cuda_kernel.cu) and by the host code (aad_a1_cuda.c)
//
//   job[0..4]                        H[5]: SHA1 state after the chunks that do not depend on x
//   job[5]                           number of chunks that depend on x (1, 2 or 3)
//   job[6]                           number of inner bits (each thread walks through 2^inner_bits values of x in Gray code order)
//   job[8 + 16 * c + i]              word i of chunk c for x = 0
//   job[64 + 48 * k + 16 * c + i]    XOR mask to apply to word i of chunk c when bit k of x is flipped (k = 0..39)
//

#ifndef AAD_A1_CUDA_JOB
#define AAD_A1_CUDA_JOB

#define A1C_NBITS        40
#define A1C_OFF_H         0
#define A1C_OFF_NCHUNKS   5
#define A1C_OFF_INNER     6
#define A1C_OFF_BASE      8
#define A1C_OFF_TABLE    64
#define A1C_WORDS        (A1C_OFF_TABLE + 48 * A1C_NBITS)

// the storage area (see the assignment text): word 0 is the index of the first free word, each hit uses two words
#define A1C_STORAGE_WORDS 1024

#endif
