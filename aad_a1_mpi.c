//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// MPI version of the search (one SIMD engine in each MPI process)
//
//   mpirun -np N ./aad_a1_mpi search <engine> <input> <output>
//   mpirun -np N ./aad_a1_mpi bench <engine> <input> [-t seconds]
//
// The search space is the same as in aad_a1.c: blocks of 2^24 values of x.  The work is done in rounds.  In round k
// the process with rank r (0 <= r < N) searches block k*N+r, so no block is searched twice and no block is skipped.
// At the end of each round the processes exchange what they found (MPI_Allreduce):
//   * search: the lowest block number with a hit, and then the lowest x of that block; the search stops at the
//     first round with a hit, so the result is the same as that of the single process program (the first block
//     with a hit) whatever the number of processes;
//   * bench: hits are ignored and the rounds stop when the time limit expires in any of the processes.
// All the processes read the input file by themselves (they must see the same file); process 0 writes the output.
//

#define _GNU_SOURCE
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mpi.h>
#include "aad_data_types.h"
#include "aad_utilities.h"
#include "aad_a1_engines.h"

#define NO_HIT  (~(u64_t)0)

static int trailing_zero_bits(const u32_t hash[5])
{
  int n = 0;

  for(int i = 4;i >= 0;i--)
    for(int b = 0;b < 32;b++)
    {
      if(((hash[i] >> b) & 1u) != 0u)
        return n;
      n++;
    }
  return n;
}

int main(int argc,char **argv)
{
  int rank,n_procs,bench,rounds = 0;
  double seconds = 60.0,t0,elapsed;
  const a1_engine_t *engine;
  u64_t max_block,x_found = NO_HIT;
  a1_job_t J;

  MPI_Init(&argc,&argv);
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  MPI_Comm_size(MPI_COMM_WORLD,&n_procs);
  for(int i = 1;i + 1 < argc;i++)
    if(strcmp(argv[i],"-t") == 0)
    {
      seconds = atof(argv[i + 1]);
      memmove((void *)&argv[i],(const void *)&argv[i + 2],(size_t)(argc - i - 2) * sizeof(char *));
      argc -= 2;
      i--;
    }
  bench = (argc == 4 && strcmp(argv[1],"bench") == 0);
  if(!bench && !(argc == 5 && strcmp(argv[1],"search") == 0))
  {
    if(rank == 0)
      fprintf(stderr,"usage: mpirun -np N aad_a1_mpi search <engine> <input> <output>\n"
                     "       mpirun -np N aad_a1_mpi bench <engine> <input> [-t seconds]\n");
    MPI_Finalize();
    return 1;
  }
  engine = a1_find_engine(argv[2]);
  if(engine == NULL)
  {
    if(rank == 0)
      fprintf(stderr,"unknown or unsupported engine %s\n",argv[2]);
    MPI_Finalize();
    return 1;
  }
  if(a1_job_from_file(&J,argv[3]) != 0)
    MPI_Abort(MPI_COMM_WORLD,1);
  max_block = 1ul << (A1_NBITS - (J.inner_bits + A1_LANE_BITS));
  if(rank == 0)
    fprintf(stderr,"%s: %s file, %d SHA1 chunk%s per attempt, engine %s, %d MPI process%s\n",argv[3],J.type_name,J.n_chunks,(J.n_chunks == 1) ? "" : "s",engine->name,n_procs,(n_procs == 1) ? "" : "es");
  //
  // the rounds
  //
  MPI_Barrier(MPI_COMM_WORLD);
  t0 = MPI_Wtime();
  for(;;)
  {
    u64_t hits[64],block,mine[2],all[2];
    int n_hits;

    block = (bench ? 1000ul : 0ul) + (u64_t)rounds * (u64_t)n_procs + (u64_t)rank;
    if(block >= max_block)
      break;
    n_hits = engine->fn(&J,block,hits,64);
    rounds++;
    // mine[0] = my block number if it has a hit;  mine[1] = 0 if my time is over
    mine[0] = (!bench && n_hits > 0) ? block : NO_HIT;
    mine[1] = (bench && MPI_Wtime() - t0 >= seconds) ? 0ul : 1ul;
    MPI_Allreduce(mine,all,2,MPI_UINT64_T,MPI_MIN,MPI_COMM_WORLD);
    if(all[0] != NO_HIT)
    { // a hit in this round: the lowest x of the lowest block wins
      u64_t my_x = NO_HIT;

      if(all[0] == block)
        for(int i = 0;i < n_hits;i++)
          if(hits[i] < my_x)
            my_x = hits[i];
      MPI_Allreduce(&my_x,&x_found,1,MPI_UINT64_T,MPI_MIN,MPI_COMM_WORLD);
      break;
    }
    if(all[1] == 0ul)
      break;
  }
  elapsed = MPI_Wtime() - t0;
  //
  // report (process 0 only; all the processes did the same number of rounds)
  //
  if(rank == 0)
  {
    double updates = (double)rounds * (double)n_procs * (double)(1ul << (J.inner_bits + A1_LANE_BITS)) * (double)J.n_chunks;

    if(bench)
      printf("bench mpi %-7s %-3s processes=%d chunks/attempt=%d  %d blocks, %.2f s: %.0f chunk updates (%.2f million per second, %.4g per minute)\n",engine->name,J.type_name,n_procs,J.n_chunks,
             rounds * n_procs,elapsed,updates,1.0e-6 * updates / elapsed,60.0 * updates / elapsed);
    else if(x_found == NO_HIT)
      fprintf(stderr,"no hit found (the entire search space was searched?)\n");
    else
    {
      u32_t hash[5];
      char s[48];

      a1_apply(&J,x_found);
      a1_sha1(J.file,J.file_size,hash);
      a1_hash_to_string(hash,s);
      fprintf(stderr,"hit for x = %lu (0x%010lx) after %d blocks, %.2f s, %.2f million chunk updates per second\n",(unsigned long)x_found,(unsigned long)x_found,rounds * n_procs,elapsed,1.0e-6 * updates / elapsed);
      if((hash[4] & A1_ZMASK) != 0u)
      {
        fprintf(stderr,"internal error: the hash of the modified file is %s\n",s);
        MPI_Abort(MPI_COMM_WORLD,1);
      }
      if(a1_write_file(argv[4],J.file,J.file_size) != 0)
        MPI_Abort(MPI_COMM_WORLD,1);
      printf("%s  %s  (%d trailing zero bits)\n",s,argv[4],trailing_zero_bits(hash));
    }
  }
  MPI_Finalize();
  return 0;
}
