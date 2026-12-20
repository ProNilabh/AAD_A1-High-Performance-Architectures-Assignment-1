//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// WebAssembly build (see aad_a1_wasm.c): a WebAssembly module has no C library, so this file has the few functions
// of the C library that the shared code (aad_a1_job.h) needs
//   * memory: malloc() takes memory from the end of the module memory and never gives it back (the module handles
//     one file and is then thrown away)
//   * sscanf(): only what is needed to read the header of a PPM file (white space, ordinary characters, %d and %n)
//   * files: there are none (aad_a1_wasm.js reads and writes the files), all the functions fail
//
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern unsigned char __heap_base;
static size_t heap_top = 0;

void *malloc(size_t n)
{
  size_t p,pages;

  if(heap_top == 0)
    heap_top = (size_t)&__heap_base;
  p = (heap_top + 63) & ~(size_t)63;
  pages = __builtin_wasm_memory_size(0);
  if(p + n > pages * 65536)
    if(__builtin_wasm_memory_grow(0,(p + n - pages * 65536 + 65535) / 65536) == (size_t)-1)
      return NULL;
  heap_top = p + n;
  return (void *)p;
}

void free(void *p) { (void)p; }

void *memcpy(void *dst,const void *src,size_t n) { unsigned char *d = dst; const unsigned char *s = src; while(n-- > 0) *d++ = *s++; return dst; }
void *memset(void *dst,int c,size_t n) { unsigned char *d = dst; while(n-- > 0) *d++ = (unsigned char)c; return dst; }
int memcmp(const void *a,const void *b,size_t n) { const unsigned char *p = a,*q = b; for(;n-- > 0;p++,q++) if(*p != *q) return (int)*p - (int)*q; return 0; }
int strcmp(const char *a,const char *b) { while(*a != '\0' && *a == *b) { a++; b++; } return (int)(unsigned char)*a - (int)(unsigned char)*b; }
size_t strlen(const char *s) { size_t n = 0; while(s[n] != '\0') n++; return n; }

FILE *stderr = NULL;
FILE *fopen(const char *name,const char *mode) { (void)name; (void)mode; return NULL; }
int fclose(FILE *fp) { (void)fp; return 0; }
size_t fread(void *p,size_t size,size_t n,FILE *fp) { (void)p; (void)size; (void)n; (void)fp; return 0; }
size_t fwrite(const void *p,size_t size,size_t n,FILE *fp) { (void)p; (void)size; (void)n; (void)fp; return 0; }
int fseek(FILE *fp,long offset,int whence) { (void)fp; (void)offset; (void)whence; return -1; }
long ftell(FILE *fp) { (void)fp; return -1; }
int fprintf(FILE *fp,const char *format,...) { (void)fp; (void)format; return 0; }
int sprintf(char *s,const char *format,...) { (void)format; s[0] = '\0'; return 0; }

int sscanf(const char *s,const char *format,...)
{
  const char *p = s;
  int n = 0;
  va_list ap;

  va_start(ap,format);
  for(;*format != '\0';format++)
    if(*format == ' ')
      while(*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
        p++;
    else if(format[0] == '%' && format[1] == 'd')
    {
      int v = 0,digits = 0;

      format++;
      while(*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
        p++;
      for(;*p >= '0' && *p <= '9' && digits < 9;p++,digits++)
        v = 10 * v + (int)(*p - '0');
      if(digits == 0)
        break;
      *va_arg(ap,int *) = v;
      n++;
    }
    else if(format[0] == '%' && format[1] == 'n')
    {
      format++;
      *va_arg(ap,int *) = (int)(p - s);
    }
    else if(*p == *format)
      p++;
    else
      break;
  va_end(ap);
  return n;
}
