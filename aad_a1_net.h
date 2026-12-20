//
// Arquiteturas de Alto Desempenho 2026/2027 --- assignment A1
//
// One server and many clients (TCP sockets)
//
//   server:  aad_a1 serve <port> <input file> <output file>
//   client:  aad_a1 client <host> <port> <engine> [-j threads]
//
// The server sends the input file to each client and then hands out blocks of the search space (2^24 values
// of x each) as the clients ask for them; the clients may use any engine (scalar, avx, avx2, avx512, shani) and
// may run on any machine that can reach the server.  When a client finds a hit it reports it; the server
// verifies it (SHA1 of the entire modified file), writes the output file and tells all clients to stop.
//
// protocol (text lines, except for the file contents):
//   server -> client:  "JOB <type> <size>\n" followed by <size> bytes (the input file)
//   client -> server:  "NEXT\n"
//   server -> client:  "BLOCK <n>\n"  or  "STOP\n"
//   client -> server:  "FOUND <n> <x>\n"   (instead of the next "NEXT")
//   server -> client:  "STOP\n"
//
// limitations: a block given to a client that dies is not given to another client; the hit reported by the first
// client that finds one is used (not necessarily the one with the smallest x)
//

#ifndef AAD_A1_NET
#define AAD_A1_NET

#include <errno.h>
#include <stdarg.h>
#include <sys/select.h>
#include <pthread.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>

static int net_write_all(int fd,const void *data,size_t n)
{
  const char *p = (const char *)data;

  while(n > 0u)
  {
    ssize_t r = send(fd,(const void *)p,n,MSG_NOSIGNAL);
    if(r <= 0)
      return -1;
    p += r;
    n -= (size_t)r;
  }
  return 0;
}

static int net_read_all(int fd,void *data,size_t n)
{
  char *p = (char *)data;

  while(n > 0u)
  {
    ssize_t r = recv(fd,(void *)p,n,0);
    if(r <= 0)
      return -1;
    p += r;
    n -= (size_t)r;
  }
  return 0;
}

static int net_read_line(int fd,char *line,size_t size)
{
  size_t n = 0u;

  while(n + 1u < size)
  {
    char c;
    if(recv(fd,(void *)&c,1u,0) != 1)
      return -1;
    if(c == '\n')
      break;
    line[n++] = c;
  }
  line[n] = '\0';
  return 0;
}

static int net_printf(int fd,const char *fmt,...) __attribute__((format(printf,2,3)));
static int net_printf(int fd,const char *fmt,...)
{
  char buf[256];
  va_list ap;

  va_start(ap,fmt);
  (void)vsnprintf(buf,sizeof(buf),fmt,ap);
  va_end(ap);
  return net_write_all(fd,(const void *)buf,strlen(buf));
}


//
// server
//

typedef struct
{
  a1_job_t job;             // used only to verify the hits (protected by the mutex)
  u08_t *input;             // the input file contents
  size_t input_size;
  const char *output_name;
  pthread_mutex_t mutex;
  u64_t next_block;
  u64_t max_block;
  int found;
  u64_t x;
  u64_t blocks_given;
  double t0;
}
a1_server_t;

typedef struct
{
  a1_server_t *S;
  int fd;
  char address[64];
}
a1_server_client_t;

static void *a1_server_client_thread(void *arg)
{
  a1_server_client_t *cl = (a1_server_client_t *)arg;
  a1_server_t *S = cl->S;
  u64_t my_blocks = 0ul;
  char line[128];

  if(net_printf(cl->fd,"JOB %s %lu\n",S->job.type_name,(unsigned long)S->input_size) != 0 || net_write_all(cl->fd,(const void *)S->input,S->input_size) != 0)
    goto done;
  while(net_read_line(cl->fd,line,sizeof(line)) == 0)
  {
    if(strcmp(line,"NEXT") == 0)
    {
      u64_t block = ~0ul;
      pthread_mutex_lock(&S->mutex);
      if(!S->found && S->next_block < S->max_block)
        block = S->next_block++;
      pthread_mutex_unlock(&S->mutex);
      if(block == ~0ul)
      {
        (void)net_printf(cl->fd,"STOP\n");
        break;
      }
      my_blocks++;
      if(net_printf(cl->fd,"BLOCK %lu\n",(unsigned long)block) != 0)
        break;
    }
    else if(strncmp(line,"FOUND ",6) == 0)
    {
      unsigned long block,x;
      if(sscanf(&line[6],"%lu %lu",&block,&x) == 2)
      {
        u32_t hash[5];
        char s[48];
        pthread_mutex_lock(&S->mutex);
        a1_apply(&S->job,(u64_t)x);
        a1_sha1(S->job.file,S->job.file_size,hash);
        a1_hash_to_string(hash,s);
        if((hash[4] & A1_ZMASK) == 0u && !S->found)
        {
          S->found = 1;
          S->x = (u64_t)x;
          fprintf(stderr,"server: client %s found x = %lu in block %lu, hash %s\n",cl->address,x,block,s);
          if(a1_write_file(S->output_name,S->job.file,S->job.file_size) != 0)
            S->found = 0;
        }
        else if((hash[4] & A1_ZMASK) != 0u)
          fprintf(stderr,"server: client %s reported a bad hit (x = %lu)\n",cl->address,x);
        pthread_mutex_unlock(&S->mutex);
      }
      (void)net_printf(cl->fd,"STOP\n");
      break;
    }
    else
      break;
  }
done:
  fprintf(stderr,"server: client %s done (%lu blocks)\n",cl->address,(unsigned long)my_blocks);
  pthread_mutex_lock(&S->mutex);
  S->blocks_given += my_blocks;
  pthread_mutex_unlock(&S->mutex);
  close(cl->fd);
  free((void *)cl);
  return NULL;
}

static int a1_serve(int port,const char *input_name,const char *output_name)
{
  static a1_server_t S;
  struct sockaddr_in addr;
  int listen_fd,one = 1;
  struct timespec ts;

  memset((void *)&S,0,sizeof(S));
  if(a1_type_from_name(input_name,&S.job.type) != 0 || a1_read_file(input_name,&S.input,&S.input_size) != 0 || a1_job_create(&S.job,S.job.type,S.input,S.input_size) != 0)
    return 1;
  S.output_name = output_name;
  S.max_block = 1ul << (A1_NBITS - (S.job.inner_bits + A1_LANE_BITS));
  pthread_mutex_init(&S.mutex,NULL);
  listen_fd = socket(AF_INET,SOCK_STREAM,0);
  (void)setsockopt(listen_fd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
  memset((void *)&addr,0,sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  addr.sin_port = htons((unsigned short)port);
  if(listen_fd < 0 || bind(listen_fd,(struct sockaddr *)&addr,sizeof(addr)) != 0 || listen(listen_fd,64) != 0)
  {
    fprintf(stderr,"server: unable to listen on port %d\n",port);
    return 1;
  }
  fprintf(stderr,"server: %s (%s file), listening on port %d\n",input_name,S.job.type_name,port);
  S.t0 = wall_seconds();
  while(1)
  {
    struct sockaddr_in peer;
    socklen_t len = (socklen_t)sizeof(peer);
    fd_set fds;
    struct timeval tv = { 1,0 };
    int r,done;
    FD_ZERO(&fds);
    FD_SET(listen_fd,&fds);
    r = select(listen_fd + 1,&fds,NULL,NULL,&tv);
    pthread_mutex_lock(&S.mutex);
    done = S.found;
    pthread_mutex_unlock(&S.mutex);
    if(done)
      break;
    if(r > 0 && FD_ISSET(listen_fd,&fds))
    {
      a1_server_client_t *cl = (a1_server_client_t *)malloc(sizeof(*cl));
      pthread_t th;
      cl->S = &S;
      cl->fd = accept(listen_fd,(struct sockaddr *)&peer,&len);
      if(cl->fd < 0)
      {
        free((void *)cl);
        continue;
      }
      snprintf(cl->address,sizeof(cl->address),"%s:%d",inet_ntoa(peer.sin_addr),(int)ntohs(peer.sin_port));
      fprintf(stderr,"server: client %s connected\n",cl->address);
      pthread_create(&th,NULL,a1_server_client_thread,(void *)cl);
      pthread_detach(th);
    }
  }
  // give the clients some time to receive STOP
  ts.tv_sec = 2;
  ts.tv_nsec = 0;
  nanosleep(&ts,NULL);
  fprintf(stderr,"server: finished after %.1f s (%lu blocks given)\n",wall_seconds() - S.t0,(unsigned long)S.next_block);
  close(listen_fd);
  return 0;
}


//
// client
//

static int a1_client(const char *host,int port,const a1_engine_t *engine,int n_threads)
{
  a1_job_t J;
  int fds[256];
  int found = 0;
  u64_t found_x = 0ul,n_blocks = 0ul;
  double t0;
  char port_string[16],line[128];

  if(n_threads < 1 || n_threads > 256)
    n_threads = 1;
  snprintf(port_string,sizeof(port_string),"%d",port);
  // open one connection per thread; the job is built from the data received on the first one
  for(int t = 0;t < n_threads;t++)
  {
    struct addrinfo hints,*res;
    char type[16];
    unsigned long size;
    u08_t *data;
    memset((void *)&hints,0,sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if(getaddrinfo(host,port_string,&hints,&res) != 0)
    {
      fprintf(stderr,"client: unable to resolve %s\n",host);
      return 1;
    }
    fds[t] = socket(res->ai_family,res->ai_socktype,res->ai_protocol);
    if(fds[t] < 0 || connect(fds[t],res->ai_addr,res->ai_addrlen) != 0)
    {
      fprintf(stderr,"client: unable to connect to %s:%d\n",host,port);
      return 1;
    }
    freeaddrinfo(res);
    if(net_read_line(fds[t],line,sizeof(line)) != 0 || sscanf(line,"JOB %15s %lu",type,&size) != 2)
    {
      fprintf(stderr,"client: bad answer from the server\n");
      return 1;
    }
    data = (u08_t *)malloc((size_t)size + 1u);
    if(net_read_all(fds[t],(void *)data,(size_t)size) != 0)
    {
      fprintf(stderr,"client: unable to receive the file\n");
      return 1;
    }
    data[size] = 0u;
    if(t == 0)
    {
      a1_type_t tp = A1_PDF;
      if(strcmp(type,"png") == 0) tp = A1_PNG;
      else if(strcmp(type,"ppm") == 0) tp = A1_PPM;
      else if(strcmp(type,"jpg") == 0) tp = A1_JPG;
      if(a1_job_create(&J,tp,data,(size_t)size) != 0)
        return 1;
      fprintf(stderr,"client: %s file received (%lu bytes), engine %s, %d thread%s\n",type,size,engine->name,n_threads,(n_threads == 1) ? "" : "s");
    }
    free((void *)data);
  }
  t0 = wall_seconds();
# pragma omp parallel num_threads(n_threads)
  {
#   ifdef _OPENMP
    const int t = omp_get_thread_num();
#   else
    const int t = 0;
#   endif
    u64_t hits[64];
    char reply[128]; // one buffer per thread (the buffer line[] is shared by all threads)

    while(1)
    {
      unsigned long block;
      if(net_printf(fds[t],"NEXT\n") != 0 || net_read_line(fds[t],reply,sizeof(reply)) != 0 || sscanf(reply,"BLOCK %lu",&block) != 1)
        break;
      int n_hits = engine->fn(&J,(u64_t)block,hits,64);
      (void)__atomic_fetch_add(&n_blocks,1ul,__ATOMIC_RELAXED);
      if(n_hits > 0)
      {
        u64_t best = hits[0];
        for(int i = 1;i < n_hits;i++)
          if(hits[i] < best)
            best = hits[i];
        (void)net_printf(fds[t],"FOUND %lu %lu\n",block,(unsigned long)best);
        (void)net_read_line(fds[t],reply,sizeof(reply));
        found = 1;
        found_x = best;
        break;
      }
    }
  }
  fprintf(stderr,"client: %lu blocks in %.1f s (%.2f million chunk updates per second)%s\n",(unsigned long)n_blocks,wall_seconds() - t0,
          1.0e-6 * (double)n_blocks * (double)(1ul << (J.inner_bits + A1_LANE_BITS)) * (double)J.n_chunks / (wall_seconds() - t0),
          found ? " --- found a hit!" : "");
  if(found)
    fprintf(stderr,"client: x = %lu\n",(unsigned long)found_x);
  for(int t = 0;t < n_threads;t++)
    close(fds[t]);
  return 0;
}

#endif
