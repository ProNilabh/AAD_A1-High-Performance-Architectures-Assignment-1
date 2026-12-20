// WebAssembly build: the declarations of <stdlib.h> used by the shared code (see wasm_libc/libc.c)
#ifndef WASM_LIBC_STDLIB
#define WASM_LIBC_STDLIB
#include <stddef.h>
void *malloc(size_t n);
void free(void *p);
#endif
