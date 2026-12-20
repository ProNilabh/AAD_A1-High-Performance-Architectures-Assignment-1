// WebAssembly build: the declarations of <string.h> used by the shared code (see wasm_libc/libc.c)
#ifndef WASM_LIBC_STRING
#define WASM_LIBC_STRING
#include <stddef.h>
void *memcpy(void *dst,const void *src,size_t n);
void *memset(void *dst,int c,size_t n);
int memcmp(const void *a,const void *b,size_t n);
int strcmp(const char *a,const char *b);
size_t strlen(const char *s);
#endif
