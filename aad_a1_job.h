//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// Description of a "search job": a file whose last bytes can be changed (in 2^40 different ways) and whose
// SHA1 secure hash we want to end with 32 zero bits.
//
// Supported file types (the variable bytes are always near the end of the file):
//   PDF --- a comment line ("%...") is inserted just before the last "startxref"
//   PNG --- a tEXt chunk (with its CRC) is inserted just before the IEND chunk
//   PPM --- the least significant bits of the last 40 bytes of the RGB data are changed
//   JPG --- a comment segment (COM, 0xFFFE) is inserted just before the EOI marker (the extra file type)
//
// The key observation is that the variable part of the file is an AFFINE function (over GF(2)) of the 40
// bits of the search index x: the counter characters are 0x40 | (5 bits), the CRC is linear (up to a
// constant) and the PPM bits are single bit flips.  Thus, the contents of the last SHA1 chunk(s) of the
// message for index x is
//         base  XOR  (XOR of delta[k] for all bits k set in x)
// where base is the data for x=0 and delta[k] is the (sparse) change produced by bit k.  Walking through
// x in Gray code order (only one bit changes at a time) costs one or two XORs per attempt.
//
// All chunks before the first chunk that has a variable byte are constant; their SHA1 state is computed
// only once (the H[] array).
//

#ifndef AAD_A1_JOB
#define AAD_A1_JOB

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aad_data_types.h"
#include "aad_sha1_cpu.h"
#include "aad_png_crc.h"

#define A1_NBITS            40  // number of variable bits (search space: 2^40 files)
#define A1_MAX_CHUNKS        3  // maximum number of SHA1 chunks that depend on the variable bits
#define A1_MAX_DELTAS        4  // maximum number of 32-bit words changed by one bit flip
#define A1_LANE_BITS         4  // a block contains 16 "lanes"
#define A1_INNER_BITS       20  // default number of bits walked in Gray code order (one lane, one block)
#define A1_BLOCK_BITS       (A1_INNER_BITS + A1_LANE_BITS)
#define A1_COUNTER_OFFSET   16  // the counter starts at this offset (modulo 64) of a SHA1 chunk

typedef enum { A1_PDF = 0, A1_PNG, A1_PPM, A1_JPG } a1_type_t;

typedef struct
{
  u32_t mask;  // bits to flip
  u08_t chunk; // chunk index (0 to n_chunks-1)
  u08_t word;  // word index (0 to 15)
}
a1_delta_t;

typedef struct
{
  a1_type_t type;
  const char *type_name;
  u08_t *file;          // the file contents (for the current value of x), modified in place by a1_apply()
  size_t file_size;
  size_t var_start;     // offset of the first variable byte
  size_t counter_off;   // PDF, PNG, JPG: offset of the 8 character counter
  size_t crc_start;     // PNG: offset of the first byte covered by the CRC (the chunk type)
  size_t crc_len;       // PNG: number of bytes covered by the CRC
  size_t crc_off;       // PNG: offset of the CRC
  size_t lsb_off;       // PPM: offset of the first byte whose least significant bit is variable
  int inner_bits;       // number of bits walked in Gray code order
  u32_t H[5];           // SHA1 state after the constant chunks
  int n_chunks;         // number of chunks that depend on x
  u32_t base[A1_MAX_CHUNKS][16];            // chunk data for x = 0 (as 32-bit big endian words)
  int n_delta[A1_NBITS];                    // number of changed words for each bit
  a1_delta_t delta[A1_NBITS][A1_MAX_DELTAS];
}
a1_job_t;


//
// small utilities
//

__attribute__((unused))
static u32_t a1_be32(const u08_t *p)
{
  return ((u32_t)p[0] << 24) | ((u32_t)p[1] << 16) | ((u32_t)p[2] << 8) | (u32_t)p[3];
}

__attribute__((unused))
static int a1_read_file(const char *name,u08_t **data,size_t *size)
{
  FILE *fp = fopen(name,"rb");
  long n;

  if(fp == NULL || fseek(fp,0L,SEEK_END) != 0 || (n = ftell(fp)) < 0 || fseek(fp,0L,SEEK_SET) != 0)
  {
    if(fp != NULL)
      fclose(fp);
    fprintf(stderr,"unable to open %s\n",name);
    return -1;
  }
  *data = (u08_t *)malloc((size_t)n + 1u);
  if(*data == NULL || fread((void *)*data,(size_t)1,(size_t)n,fp) != (size_t)n)
  {
    fclose(fp);
    fprintf(stderr,"unable to read %s\n",name);
    return -1;
  }
  fclose(fp);
  (*data)[n] = 0u; // NUL terminated (to be able to use sscanf() on the PPM header)
  *size = (size_t)n;
  return 0;
}

__attribute__((unused))
static int a1_write_file(const char *name,const u08_t *data,size_t size)
{
  FILE *fp = fopen(name,"wb");

  if(fp == NULL || fwrite((const void *)data,(size_t)1,size,fp) != size || fclose(fp) != 0)
  {
    fprintf(stderr,"unable to write %s\n",name);
    return -1;
  }
  return 0;
}


//
// SHA1 of an entire buffer (straightforward use of the reference sha1_update(), independent of the search engines)
//

__attribute__((unused))
static void a1_sha1(const u08_t *data,size_t size,u32_t hash[5])
{
  u32_t chunk[16];
  u08_t last[128];
  size_t i,n_full = size / 64u,rest = size % 64u,last_size;
  u64_t n_bits = 8ul * (u64_t)size;

  hash[0] = initial_H0; hash[1] = initial_H1; hash[2] = initial_H2; hash[3] = initial_H3; hash[4] = initial_H4;
  for(i = 0;i < n_full;i++)
  {
    for(int j = 0;j < 16;j++)
      chunk[j] = a1_be32(&data[64u * i + 4u * (size_t)j]);
    sha1_update(chunk,hash);
  }
  memset((void *)last,0,sizeof(last));
  memcpy((void *)last,(const void *)&data[64u * n_full],rest);
  last[rest] = 0x80u;
  last_size = (rest < 56u) ? 64u : 128u;
  for(int j = 0;j < 8;j++)
    last[last_size - 8u + (size_t)j] = (u08_t)(n_bits >> (56 - 8 * j));
  for(size_t off = 0;off < last_size;off += 64u)
  {
    for(int j = 0;j < 16;j++)
      chunk[j] = a1_be32(&last[off + 4u * (size_t)j]);
    sha1_update(chunk,hash);
  }
}

__attribute__((unused))
static void a1_hash_to_string(const u32_t hash[5],char *s)
{
  sprintf(s,"%08x%08x%08x%08x%08x",hash[0],hash[1],hash[2],hash[3],hash[4]);
}


//
// the variable part of the file as a function of x (0 <= x < 2^40)
//

__attribute__((unused))
static void a1_apply(a1_job_t *J,u64_t x)
{
  if(J->type == A1_PPM)
  {
    for(int k = 0;k < A1_NBITS;k++)
    {
      u08_t *p = &J->file[J->lsb_off + (size_t)k];
      *p = (u08_t)((*p & 0xFEu) | (u08_t)((x >> k) & 1u));
    }
    return;
  }
  for(int i = 0;i < 8;i++)
    J->file[J->counter_off + 7u - (size_t)i] = (u08_t)(0x40u | (u08_t)((x >> (5 * i)) & 31u)); // '@', 'A'..'Z', '[', '\', ']', '^', '_'
  if(J->type == A1_PNG)
  {
    u32_t crc = compute_png_crc((const char *)&J->file[J->crc_start],(int)J->crc_len);
    for(int i = 0;i < 4;i++)
      J->file[J->crc_off + (size_t)i] = (u08_t)(crc >> (24 - 8 * i));
  }
}


//
// the last chunks of the padded message (from the first chunk with variable bytes up to the end), as big endian words
//

__attribute__((unused))
static int a1_tail_words(const a1_job_t *J,int *n_chunks,u32_t out[A1_MAX_CHUNKS][16])
{
  size_t first = (J->var_start / 64u) * 64u;
  size_t padded = ((J->file_size + 9u + 63u) / 64u) * 64u;
  size_t len = J->file_size - first;
  u08_t buf[A1_MAX_CHUNKS * 64];
  u64_t n_bits = 8ul * (u64_t)J->file_size;

  if(padded - first > sizeof(buf))
    return -1;
  memset((void *)buf,0,sizeof(buf));
  memcpy((void *)buf,(const void *)&J->file[first],len);
  buf[len] = 0x80u;
  for(int j = 0;j < 8;j++)
    buf[padded - first - 8u + (size_t)j] = (u08_t)(n_bits >> (56 - 8 * j));
  *n_chunks = (int)((padded - first) / 64u);
  for(int c = 0;c < *n_chunks;c++)
    for(int i = 0;i < 16;i++)
      out[c][i] = a1_be32(&buf[64 * c + 4 * i]);
  return 0;
}


//
// chunk data for a given x (lane and inner bits included): base XOR deltas
//

__attribute__((unused))
static void a1_config(const a1_job_t *J,u64_t x,u32_t cfg[A1_MAX_CHUNKS][16])
{
  memcpy((void *)cfg,(const void *)J->base,sizeof(J->base));
  for(int k = 0;k < A1_NBITS;k++)
    if(((x >> k) & 1u) != 0u)
      for(int d = 0;d < J->n_delta[k];d++)
        cfg[J->delta[k][d].chunk][J->delta[k][d].word] ^= J->delta[k][d].mask;
}


//
// compute H[], base[][] and delta[][][] (and test that the search index really is an affine function)
//

__attribute__((unused))
static int a1_finish(a1_job_t *J)
{
  u32_t t[A1_MAX_CHUNKS][16],cfg[A1_MAX_CHUNKS][16];
  int n,first_chunk;
  u64_t r;

  J->inner_bits = A1_INNER_BITS;
  a1_apply(J,0ul);
  if(a1_tail_words(J,&J->n_chunks,J->base) != 0)
  {
    fprintf(stderr,"a1_finish: too many chunks depend on the variable bytes\n");
    return -1;
  }
  // SHA1 state after the constant chunks
  first_chunk = (int)(J->var_start / 64u);
  J->H[0] = initial_H0; J->H[1] = initial_H1; J->H[2] = initial_H2; J->H[3] = initial_H3; J->H[4] = initial_H4;
  for(int c = 0;c < first_chunk;c++)
  {
    u32_t chunk[16];
    for(int i = 0;i < 16;i++)
      chunk[i] = a1_be32(&J->file[64u * (size_t)c + 4u * (size_t)i]);
    sha1_update(chunk,J->H);
  }
  // deltas
  for(int k = 0;k < A1_NBITS;k++)
  {
    a1_apply(J,1ul << k);
    if(a1_tail_words(J,&n,t) != 0 || n != J->n_chunks)
      return -1;
    J->n_delta[k] = 0;
    for(int c = 0;c < n;c++)
      for(int i = 0;i < 16;i++)
        if(t[c][i] != J->base[c][i])
        {
          if(J->n_delta[k] >= A1_MAX_DELTAS)
          {
            fprintf(stderr,"a1_finish: too many deltas\n");
            return -1;
          }
          J->delta[k][J->n_delta[k]].chunk = (u08_t)c;
          J->delta[k][J->n_delta[k]].word = (u08_t)i;
          J->delta[k][J->n_delta[k]].mask = t[c][i] ^ J->base[c][i];
          J->n_delta[k]++;
        }
  }
  a1_apply(J,0ul);
  // test: for random x, the composition of the deltas must give the real data
  r = 0x9E3779B97F4A7C15ul;
  for(int test = 0;test < 200;test++)
  {
    u64_t x;
    r = 6364136223846793005ul * r + 1442695040888963407ul;
    x = (r >> 20) & ((1ul << A1_NBITS) - 1ul);
    a1_apply(J,x);
    if(a1_tail_words(J,&n,t) != 0)
      return -1;
    a1_config(J,x,cfg);
    for(int c = 0;c < n;c++)
      for(int i = 0;i < 16;i++)
        if(t[c][i] != cfg[c][i])
        {
          fprintf(stderr,"a1_finish: the variable part is not an affine function of x (x=%lu)\n",(unsigned long)x);
          return -1;
        }
  }
  a1_apply(J,0ul);
  return 0;
}


//
// creation of the jobs: the input file is copied and the variable part is inserted
//

__attribute__((unused))
static void a1_filler(u08_t *p,size_t n)
{
  static const char pattern[] = "AAD-2026-A1-SHA1-";

  for(size_t i = 0;i < n;i++)
    p[i] = (u08_t)pattern[i % (sizeof(pattern) - 1u)];
}

__attribute__((unused))
static int a1_job_pdf(a1_job_t *J,const u08_t *in,size_t n)
{
  size_t p = n,f;
  static const char key[] = "startxref";

  if(n < 16u || memcmp((const void *)in,"%PDF-",5) != 0)
  {
    fprintf(stderr,"not a PDF file\n");
    return -1;
  }
  for(size_t i = n - (sizeof(key) - 1u);i-- > 0;)
    if(memcmp((const void *)&in[i],key,sizeof(key) - 1u) == 0)
    {
      p = i;
      break;
    }
  if(p == n)
  {
    fprintf(stderr,"startxref not found\n");
    return -1;
  }
  f = (A1_COUNTER_OFFSET + 64u - ((p + 1u) % 64u)) % 64u; // filler size, so that the counter starts at offset 16 of a chunk
  J->file_size = n + 1u + f + 8u + 1u;                    // "%" filler counter "\n"
  J->file = (u08_t *)malloc(J->file_size);
  memcpy((void *)J->file,(const void *)in,p);
  J->file[p] = (u08_t)'%';
  a1_filler(&J->file[p + 1u],f);
  J->counter_off = p + 1u + f;
  memset((void *)&J->file[J->counter_off],'@',8u);
  J->file[J->counter_off + 8u] = (u08_t)'\n';
  memcpy((void *)&J->file[J->counter_off + 9u],(const void *)&in[p],n - p);
  J->var_start = J->counter_off;
  return 0;
}

__attribute__((unused))
static int a1_job_png(a1_job_t *J,const u08_t *in,size_t n)
{
  static const u08_t signature[8] = { 137,80,78,71,13,10,26,10 };
  size_t idx = 8u,p = 0u,f,data_len;
  int found = 0;

  if(n < 20u || memcmp((const void *)in,(const void *)signature,8u) != 0)
  {
    fprintf(stderr,"not a PNG file\n");
    return -1;
  }
  while(idx + 12u <= n)
  {
    size_t len = a1_be32(&in[idx]);
    if(memcmp((const void *)&in[idx + 4u],"IEND",4u) == 0)
    {
      p = idx;
      found = 1;
      break;
    }
    idx += 12u + len;
  }
  if(!found)
  {
    fprintf(stderr,"IEND chunk not found\n");
    return -1;
  }
  f = (A1_COUNTER_OFFSET + 64u - ((p + 12u) % 64u)) % 64u; // the counter starts at p + 8 (length and type) + 4 ("AAD\0") + f
  data_len = 4u + f + 8u;
  J->file_size = n + 12u + data_len;
  J->file = (u08_t *)malloc(J->file_size);
  memcpy((void *)J->file,(const void *)in,p);
  J->file[p + 0u] = (u08_t)(data_len >> 24);
  J->file[p + 1u] = (u08_t)(data_len >> 16);
  J->file[p + 2u] = (u08_t)(data_len >> 8);
  J->file[p + 3u] = (u08_t)(data_len >> 0);
  memcpy((void *)&J->file[p + 4u],"tEXt",4u);
  memcpy((void *)&J->file[p + 8u],"AAD\0",4u); // keyword, null separator
  a1_filler(&J->file[p + 12u],f);
  J->counter_off = p + 12u + f;
  J->crc_start = p + 4u;
  J->crc_len = 4u + data_len;
  J->crc_off = p + 8u + data_len;
  memcpy((void *)&J->file[p + 12u + data_len],(const void *)&in[p],n - p);
  J->var_start = J->counter_off;
  return 0;
}

__attribute__((unused))
static int a1_job_jpg(a1_job_t *J,const u08_t *in,size_t n)
{
  size_t p,f,seg_len;

  if(n < 8u || in[0] != 0xFFu || in[1] != 0xD8u || in[n - 2u] != 0xFFu || in[n - 1u] != 0xD9u)
  {
    fprintf(stderr,"not a JPEG file (or it does not end with an EOI marker)\n");
    return -1;
  }
  p = n - 2u; // the EOI marker
  f = (A1_COUNTER_OFFSET + 64u - ((p + 4u) % 64u)) % 64u;
  seg_len = 2u + f + 8u; // the length field includes itself
  J->file_size = n + 2u + seg_len;
  J->file = (u08_t *)malloc(J->file_size);
  memcpy((void *)J->file,(const void *)in,p);
  J->file[p + 0u] = 0xFFu;
  J->file[p + 1u] = 0xFEu; // COM marker
  J->file[p + 2u] = (u08_t)(seg_len >> 8);
  J->file[p + 3u] = (u08_t)(seg_len >> 0);
  a1_filler(&J->file[p + 4u],f);
  J->counter_off = p + 4u + f;
  memcpy((void *)&J->file[J->counter_off + 8u],(const void *)&in[p],2u);
  J->var_start = J->counter_off;
  return 0;
}

__attribute__((unused))
static int a1_job_ppm(a1_job_t *J,const u08_t *in,size_t n)
{
  int w,h,max,hdr;

  if(n < 16u || sscanf((const char *)in,"P6 %d %d %d%n",&w,&h,&max,&hdr) != 3 || max != 255 || w < 1 || h < 1 || hdr < 1 || in[hdr] != (u08_t)'\n')
  {
    fprintf(stderr,"not a P6 PPM file\n");
    return -1;
  }
  hdr++;
  if((size_t)hdr + 3u * (size_t)w * (size_t)h != n || n - (size_t)hdr < (size_t)A1_NBITS)
  {
    fprintf(stderr,"bad PPM file size\n");
    return -1;
  }
  J->file_size = n;
  J->file = (u08_t *)malloc(n);
  memcpy((void *)J->file,(const void *)in,n);
  J->lsb_off = n - (size_t)A1_NBITS;
  J->var_start = J->lsb_off;
  return 0;
}

__attribute__((unused))
static int a1_type_from_name(const char *name,a1_type_t *type)
{
  size_t len = strlen(name);

  if(len > 4u && strcmp(&name[len - 4u],".pdf") == 0) { *type = A1_PDF; return 0; }
  if(len > 4u && strcmp(&name[len - 4u],".png") == 0) { *type = A1_PNG; return 0; }
  if(len > 4u && strcmp(&name[len - 4u],".ppm") == 0) { *type = A1_PPM; return 0; }
  if(len > 4u && strcmp(&name[len - 4u],".jpg") == 0) { *type = A1_JPG; return 0; }
  if(len > 5u && strcmp(&name[len - 5u],".jpeg") == 0) { *type = A1_JPG; return 0; }
  fprintf(stderr,"unknown file type: %s (expected .pdf, .png, .ppm or .jpg)\n",name);
  return -1;
}

__attribute__((unused))
static int a1_job_create(a1_job_t *J,a1_type_t type,const u08_t *in,size_t n)
{
  static const char *names[4] = { "pdf","png","ppm","jpg" };
  int r = -1;

  memset((void *)J,0,sizeof(*J));
  J->type = type;
  J->type_name = names[(int)type];
  switch(type)
  {
    case A1_PDF: r = a1_job_pdf(J,in,n); break;
    case A1_PNG: r = a1_job_png(J,in,n); break;
    case A1_PPM: r = a1_job_ppm(J,in,n); break;
    case A1_JPG: r = a1_job_jpg(J,in,n); break;
  }
  if(r != 0)
    return -1;
  return a1_finish(J);
}

__attribute__((unused))
static int a1_job_from_file(a1_job_t *J,const char *name)
{
  a1_type_t type;
  u08_t *in;
  size_t n;

  if(a1_type_from_name(name,&type) != 0 || a1_read_file(name,&in,&n) != 0)
    return -1;
  int r = a1_job_create(J,type,in,n);
  free((void *)in);
  return r;
}

#endif
