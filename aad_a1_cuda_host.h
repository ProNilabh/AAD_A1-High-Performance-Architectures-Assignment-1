//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// Host side of the CUDA search: conversion of a job (aad_a1_job.h) into the array of words that is copied to the device
//

#ifndef AAD_A1_CUDA_HOST
#define AAD_A1_CUDA_HOST

#include "aad_a1_cuda_job.h"

static void a1c_make_job_data(const a1_job_t *J,int inner_bits,u32_t *job)
{
  memset((void *)job,0,(size_t)A1C_WORDS * sizeof(u32_t));
  for(int i = 0;i < 5;i++)
    job[A1C_OFF_H + i] = J->H[i];
  job[A1C_OFF_NCHUNKS] = (u32_t)J->n_chunks;
  job[A1C_OFF_INNER] = (u32_t)inner_bits;
  for(int c = 0;c < J->n_chunks;c++)
    for(int i = 0;i < 16;i++)
      job[A1C_OFF_BASE + 16 * c + i] = J->base[c][i];
  for(int k = 0;k < A1_NBITS;k++)
    for(int d = 0;d < J->n_delta[k];d++)
      job[A1C_OFF_TABLE + 48 * k + 16 * (int)J->delta[k][d].chunk + (int)J->delta[k][d].word] ^= J->delta[k][d].mask;
}

#endif
