//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// WebAssembly build (see aad_a1_wasm.c): the few declarations of <stdio.h> used by the shared code.  There are no
// files inside the WebAssembly module (aad_a1_wasm.js reads and writes them), so these functions always fail.
//
#ifndef WASM_LIBC_STDIO
#define WASM_LIBC_STDIO
#include <stddef.h>
typedef struct wasm_file FILE;
extern FILE *stderr;
#define SEEK_SET 0
#define SEEK_END 2
FILE *fopen(const char *name,const char *mode);
int fclose(FILE *fp);
size_t fread(void *p,size_t size,size_t n,FILE *fp);
size_t fwrite(const void *p,size_t size,size_t n,FILE *fp);
int fseek(FILE *fp,long offset,int whence);
long ftell(FILE *fp);
int fprintf(FILE *fp,const char *format,...);
int sprintf(char *s,const char *format,...);
int sscanf(const char *s,const char *format,...);
#endif
