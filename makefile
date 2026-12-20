#
# Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
#
# makefile (the first part is the same as in the reference implementation)
#
#   make                 --- compile everything that can be compiled on this machine
#   make aad_a1          --- the CPU programs: scalar, AVX, AVX2, AVX512F, SHA-NI engines, OpenMP, server/client
#   make aad_a1_test     --- the same, but hashes are accepted with only 12 zero bits (used by "make test")
#   make test            --- run the self-tests (all the engines must find the same hits as the reference code)
#   make outputs         --- create the modified files (outputs/*) from the files in inputs/ (about 2 minutes with AVX512)
#   make presentation    --- create AAD_A1_presentation.pdf (cover slide from scripts/team.txt) and make its SHA1 end with 32 zero bits
#   make ENGINE=avx2 ... --- engine used by "make outputs" and "make presentation" (scalar, avx, avx2, avx512, shani);
#                            without it, the fastest SIMD engine that this processor supports is used
#   make aad_a1_cuda     --- the CUDA program (needs the CUDA toolkit; adjust CUDA_ARCH)
#   make aad_a1_mpi      --- the MPI program (needs mpicc); run it with  mpirun -np N ./aad_a1_mpi ...
#   make aad_a1_wasm.wasm --- the WebAssembly module (needs clang and lld); run it with  node aad_a1_wasm.js ...
#   make aad_a1_phone.html --- a web page that runs the WebAssembly module in a browser (to measure a smartphone)
#   make aad_a1_opencl   --- the OpenCL program (needs the OpenCL headers and library, and an OpenCL driver, for example PoCL)
#   make clean
#

ENGINE = $(shell if grep -q -w avx512f /proc/cpuinfo 2>/dev/null; then echo avx512; elif grep -q -w avx2 /proc/cpuinfo 2>/dev/null; then echo avx2; elif grep -q -w avx /proc/cpuinfo 2>/dev/null; then echo avx; else echo scalar; fi)
CUDA_DIR = /usr/local/cuda
OPENCL_DIR = $(CUDA_DIR)

#
# CUDA device architecture
#
#   GeForce GTX 1660 Ti --------------------------------------- sm_75
#   RTX A2000 Ada --------------------------------------------- sm_86
#   RTX A6000 Ada --------------------------------------------- sm_86
#   RTX 4070 -------------------------------------------------- sm_89
#   NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition --- sm_120
#
CUDA_ARCH = sm_75

#
# where the linker looks for libcuda.so: the CUDA directory, the directory where WSL 2 puts the library of the
# Windows driver, and the stub library of the toolkit (enough to link); directories that do not exist are ignored
#
CUDA_LIBS = -L$(CUDA_DIR)/lib64 -L/usr/lib/wsl/lib -L$(CUDA_DIR)/lib64/stubs -lcuda

CFLAGS = -march=native -Wall -Wextra -Wshadow -Werror -O3 -fopenmp -pthread
SRC_HEADERS = aad_data_types.h aad_utilities.h aad_sha1.h aad_sha1_cpu.h aad_png_crc.h aad_a1_sha1.h aad_a1_job.h aad_a1_engine_body.h aad_a1_engines.h aad_a1_net.h makefile

all: aad_a1 aad_a1_test parse_png

clean:
	rm -f aad_a1 aad_a1_test aad_a1_mpi aad_a1_wasm.wasm aad_a1_phone.html aad_a1_opencl aad_a1_cuda aad_a1_cuda_emul cuda_emulation/*.o cuda_emulation/emul_compare sha1_cpu_tests sha1_cuda_test aad_a1_cuda_kernel.cubin sha1_cuda_kernel.cubin parse_png a.out

aad_a1: aad_a1.c $(SRC_HEADERS)
	cc $(CFLAGS) $< -o $@

aad_a1_mpi: aad_a1_mpi.c $(SRC_HEADERS)
	mpicc $(CFLAGS) $< -o $@

#
# WebAssembly (64-bit memory model, 128-bit SIMD); there is no C library, the few functions needed are in wasm_libc/
# (if node refuses to load the module, run it with  node --experimental-wasm-memory64 aad_a1_wasm.js ...)
#
WASM_CC = clang --target=wasm64-unknown-unknown -O3 -msimd128 -mbulk-memory -Wall -Wextra -Wshadow -Werror -Wno-unused-function -nostdlib -isystem wasm_libc -Wl,--no-entry

aad_a1_wasm.wasm: aad_a1_wasm.c wasm_libc/libc.c wasm_libc/stdio.h wasm_libc/stdlib.h wasm_libc/string.h $(SRC_HEADERS)
	$(WASM_CC) aad_a1_wasm.c wasm_libc/libc.c -o $@

# one web page with the module inside, to run the search in the browser of another device (for example a smartphone)
aad_a1_phone.html: aad_a1_wasm.wasm scripts/make_phone_page.py inputs/deti_4_2_37_original.pdf
	python3 scripts/make_phone_page.py

#
# OpenCL (the kernel, aad_a1_opencl_kernel.cl, is compiled by the OpenCL driver when the program runs)
#
aad_a1_opencl: aad_a1_opencl.c aad_a1_cuda_host.h aad_a1_cuda_job.h $(SRC_HEADERS)
	cc $(CFLAGS) $< -o $@ -lOpenCL

aad_a1_test: aad_a1.c $(SRC_HEADERS)
	cc $(CFLAGS) -DA1_ZMASK=0xFFFu $< -o $@

test: aad_a1_test
	./aad_a1_test selftest inputs/deti_4_2_37_original.pdf inputs/example_frame_001_original.png inputs/aad_image.ppm inputs/aad_image.jpg

parse_png: parse_png.c aad_png_crc.h
	cc -march=native -Wall -Wextra -Wshadow -Werror -O3 $< -o $@

sha1_cpu_tests: aad_sha1_cpu_tests.c aad_sha1.h aad_data_types.h aad_utilities.h makefile
	cc -march=native -Wall -Wextra -Wshadow -Werror -O3 $< -o $@

sha1_cuda_test: aad_sha1_cuda_test.c sha1_cuda_kernel.cubin aad_sha1.h aad_data_types.h aad_utilities.h aad_cuda_utilities.h makefile
	cc -march=native -Wall -Wextra -Wshadow -Werror -O3 $< -o $@ -lcuda

sha1_cuda_kernel.cubin: aad_sha1_cuda_kernel.cu aad_sha1.h makefile
	nvcc -arch=$(CUDA_ARCH) --compiler-options -O2,-Wall,-Wextra -I$(CUDA_DIR)/include --cubin $< -o $@

#
# CUDA search
#
aad_a1_cuda_kernel.cubin: aad_a1_cuda_kernel.cu aad_a1_sha1.h aad_sha1.h makefile
	nvcc -arch=$(CUDA_ARCH) --compiler-options -O2,-Wall,-Wextra -I$(CUDA_DIR)/include --cubin $< -o $@

aad_a1_cuda: aad_a1_cuda.c aad_a1_cuda_kernel.cubin aad_a1_job.h aad_a1_cuda_compat.h aad_cuda_utilities.h $(SRC_HEADERS)
	cc -march=native -Wall -Wextra -Wshadow -Werror -O3 -I$(CUDA_DIR)/include $< -o $@ $(CUDA_LIBS) -lm

#
# the CUDA code executed on the CPU (functional test of the kernel and of the host program, it does not need a GPU, see cuda_emulation/README.txt)
# it searches for hashes with only 24 zero bits, otherwise the emulation would take too long
#
EMUL_ZMASK = 0xFFFFFFu

cuda_emulation/kernel_emul.o: aad_a1_cuda_kernel.cu aad_a1_cuda_emul.h aad_a1_cuda_job.h aad_a1_sha1.h aad_sha1.h makefile
	g++ -x c++ -include aad_a1_cuda_emul.h -march=native -O2 -Wall -Wextra -DA1_ZMASK=$(EMUL_ZMASK) -c $< -o $@

cuda_emulation/fake_cuda_driver.o: cuda_emulation/fake_cuda_driver.c cuda_emulation/cuda.h makefile
	cc -O2 -Wall -Wextra -Icuda_emulation -c $< -o $@

aad_a1_cuda_emul: aad_a1_cuda.c cuda_emulation/kernel_emul.o cuda_emulation/fake_cuda_driver.o aad_a1_cuda_host.h aad_a1_cuda_job.h aad_a1_job.h aad_cuda_utilities.h makefile
	cc -march=native -Wall -Wextra -Wshadow -Werror -O2 -DA1_ZMASK=$(EMUL_ZMASK) -Icuda_emulation $< cuda_emulation/kernel_emul.o cuda_emulation/fake_cuda_driver.o -o $@ -lstdc++ -lm

# the kernel compiled with a 12 bit mask and compared with the reference code for several ranges of x
cuda_emulation/kernel_emul_small.o: aad_a1_cuda_kernel.cu aad_a1_cuda_emul.h aad_a1_cuda_job.h aad_a1_sha1.h aad_sha1.h makefile
	g++ -x c++ -include aad_a1_cuda_emul.h -march=native -O2 -DA1_ZMASK=0x3FFu -c $< -o $@

cuda_emulation/emul_compare: cuda_emulation/emul_compare.c cuda_emulation/kernel_emul_small.o aad_a1_cuda_host.h aad_a1_cuda_job.h $(SRC_HEADERS)
	cc -march=native -Wall -Wextra -Wshadow -Werror -O2 -DA1_ZMASK=0x3FFu -I. $< cuda_emulation/kernel_emul_small.o -o $@ -lstdc++

test_cuda_emul: aad_a1_cuda_emul cuda_emulation/emul_compare
	./cuda_emulation/emul_compare inputs/deti_4_2_37_original.pdf inputs/example_frame_001_original.png inputs/aad_image.ppm inputs/aad_image.jpg
	./aad_a1_cuda_emul search inputs/aad_image.jpg /tmp/emul_out.jpg -g 16 -i 10
	./aad_a1_cuda_emul search inputs/deti_4_2_37_original.pdf /tmp/emul_out.pdf -g 16 -i 10
	sha1sum /tmp/emul_out.jpg /tmp/emul_out.pdf   # the hashes must end with (at least) 6 zero hexadecimal digits

#
# create the modified files
#
outputs: aad_a1
	mkdir -p outputs
	./aad_a1 search $(ENGINE) inputs/deti_4_2_37_original.pdf outputs/deti_4_2_37_aad.pdf
	./aad_a1 search $(ENGINE) inputs/example_frame_001_original.png outputs/example_frame_001_aad.png
	./aad_a1 search $(ENGINE) inputs/aad_image.ppm outputs/aad_image_aad.ppm
	./aad_a1 search $(ENGINE) inputs/aad_image.jpg outputs/aad_image_aad.jpg
	./aad_a1 check outputs/*
	python3 scripts/verify_outputs.py

#
# the presentation (a PDF file); the PDF is then modified by aad_a1 (a comment before startxref) so that its own SHA1 ends with 32 zero bits
#
presentation: aad_a1 scripts/team.txt scripts/make_presentation.py results/bench.log results/search_avx512.log results/server_client_test.log
	python3 scripts/make_presentation.py AAD_A1_presentation_raw.pdf
	./aad_a1 search $(ENGINE) AAD_A1_presentation_raw.pdf AAD_A1_presentation.pdf
	rm -f AAD_A1_presentation_raw.pdf
