# SHA-1 with 32 zero bits

**Arquiteturas de Alto Desempenho 2026/2027, Assignment A1, Universidade de Aveiro**
Nilabh Pandey (142032) and Sparsh Sopory (142035)

This project changes a PDF, PNG, PPM or JPEG file slightly, so that it still opens normally but its SHA-1 hash ends in at least 32 zero bits. The search is written in C with scalar, AVX, AVX2, AVX-512F and SHA-NI engines, and also runs with OpenMP, MPI, a TCP server and clients, CUDA, OpenCL and WebAssembly (in node and in a phone browser).

```
deti_4_2_37_aad.pdf   b52f632101edaad598796913d4392d9f00000000
```

On a GTX 1650 the search runs at about 3,005 million attempts per second, so an average file takes about 1.4 s.

## How it works

1. **The counter goes near the end of the file**, in a place the format ignores:
   - PDF: a `%` comment line before the last `startxref`
   - PNG: a `tEXt` chunk before `IEND` (with its CRC-32)
   - JPEG: a comment segment `FF FE` before `FF D9`
   - PPM: the lowest bit of the last 40 colour bytes
2. **The constant part is hashed once.** SHA-1 reads the file from the start, so the state before the counter is computed once and reused.
3. **One chunk per attempt.** A filler moves the counter to byte 16 of a 64-byte chunk, so the counter, the end of the file and the padding share one chunk.
4. **Base XOR deltas.** The changing chunk is a fixed base chunk XOR one fixed pattern per bit of the 40-bit counter x (the PNG's CRC is linear too). The patterns are measured, then checked on 200 random x.
5. **Gray-code order.** Consecutive values differ in one bit, so the next candidate is one XOR.
6. **76 rounds instead of 80.** Only the last hash word is tested, and it is known after round 75.

The 40 bits of x are split into a block (16 bits), a lane (4 bits) and an inner step (20 bits). A block of 2^24 values is the unit of work handed out to threads, processes, clients and the GPU.

## Results

| Implementation | Million attempts/s | Per minute |
|---|---:|---:|
| Scalar, 1 core (i5-9300H) | 6.66 | 3.99 × 10^8 |
| AVX, 1 core | 13.59 | 8.15 × 10^8 |
| AVX2, 1 core | 32.84 | 1.97 × 10^9 |
| OpenMP, 8 threads | 170.60 | 1.02 × 10^10 |
| MPI, 8 processes | 191.18 | 1.15 × 10^10 |
| Server + 2 clients × 4 threads | 154.21 | 9.25 × 10^9 |
| AVX-512F, 1 core (i7-11370H) | 142.42 | 8.55 × 10^9 |
| AVX-512F, 8 threads (i7-11370H) | 401.52 | 2.41 × 10^10 |
| CUDA, GTX 1650 | 3,004.83 | 1.80 × 10^11 |
| OpenCL (PoCL, on the CPU) | 29.65 | 1.78 × 10^9 |
| WebAssembly SIMD, node | 27.67 | 1.66 × 10^9 |
| WebAssembly SIMD, Galaxy S24 | 12.19 | 7.31 × 10^8 |

Each row is a 60-second run with hits ignored; the logs are in `results/`. The runs were made at different times on laptops whose clock changes with heat and power mode, so ratios between runs are approximate.

Extras: all 2^40 values of the PDF searched on the GPU in 385 s (246 hits, 256 expected; best 39 zero bits), a 90-frame movie whose every frame has a tuned hash, and a presentation PDF that tunes its own hash.

## Building and running

Tested on Ubuntu under WSL 2 with gcc 15, CUDA 13.5, OpenMPI, clang, node and PoCL.

```sh
make                    # CPU programs (engines chosen from /proc/cpuinfo)
make test               # every engine must find the same hits as the reference
make outputs            # create the modified files in outputs/
make aad_a1_cuda        # CUDA (set CUDA_ARCH for your card)
make aad_a1_mpi         # MPI
make aad_a1_opencl      # OpenCL
make aad_a1_wasm.wasm   # WebAssembly
make aad_a1_phone.html  # page that runs the module in a browser
make presentation       # build AAD_A1_presentation.pdf and tune its hash
```

Examples:

```sh
./aad_a1 search avx2 inputs/deti_4_2_37_original.pdf out.pdf -j 8
./aad_a1 bench avx2 inputs/aad_image.ppm -t 60
./aad_a1 serve 5000 inputs/aad_image.ppm out.ppm        # then, on other machines:
./aad_a1 client <server-ip> 5000 avx2 -j 4
mpirun -np 8 ./aad_a1_mpi search avx2 inputs/aad_image.ppm out.ppm
./aad_a1_cuda search inputs/aad_image.ppm out.ppm
./aad_a1_cuda best inputs/deti_4_2_37_original.pdf best.pdf
node aad_a1_wasm.js search simd inputs/deti_4_2_37_original.pdf out.pdf
./aad_a1 check outputs/*
python3 scripts/verify_outputs.py                        # ends with ALL OK
```

## Files

| File | What it does |
|---|---|
| `aad_a1.c` | Main CPU program: search, bench, check, selftest, server and client |
| `aad_a1_job.h` | Builds the job: filler, counter, base chunk and deltas, saved SHA-1 state |
| `aad_a1_sha1.h` | SHA-1 rounds and the 76-round shortcut |
| `aad_a1_engines.h`, `aad_a1_engine_body.h` | The search loop, included once per engine (scalar, AVX, AVX2, AVX-512F, SHA-NI) |
| `aad_a1_net.h` | TCP protocol for the server and clients |
| `aad_a1_mpi.c` | MPI version |
| `aad_a1_cuda.c`, `aad_a1_cuda_kernel.cu`, `aad_a1_cuda_*.h` | CUDA host program and kernel |
| `aad_a1_opencl.c`, `aad_a1_opencl_kernel.cl` | OpenCL version |
| `aad_a1_wasm.c`, `aad_a1_wasm.js`, `wasm_libc/` | WebAssembly module, node loader and a minimal C library |
| `aad_png_crc.h`, `aad_ppm.h`, `parse_png.c` | PNG CRC, PPM reading, PNG chunk listing |
| `cuda_emulation/` | Runs the CUDA kernel on the CPU to compare results |
| `aad_sha1*.h`, `aad_*utilities.h`, `aad_data_types.h`, `aad_sha1_*test*` | The professor's reference files (unchanged) |
| `scripts/` | Input preparation, phone page, presentation builder, output checks |
| `inputs/`, `outputs/`, `results/` | Original files, modified files, logs |