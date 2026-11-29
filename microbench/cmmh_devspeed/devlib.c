// CPU-side primitives for the CMM-H device-speed re-check (Step 1), loaded from Python via ctypes.
// All worker threads are pinned to the CPUs of `cpu_node` (one per physical core first).
// Read method (same as rw_interference.c): each thread takes 32 MiB segments in order and memcpy's them
// 1 MiB at a time into a private DDR buffer; with touch-ahead it first loads one byte per 4 KiB of the
// next 8 MiB window, so the device fetches those pages while the copy proceeds.
#define _GNU_SOURCE
#include <immintrin.h>
#include <numa.h>
#include <numaif.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#define MiB (1024ull * 1024ull)
#define CHUNK (1 * MiB)
#define SEG (32 * MiB)
#define WINDOW (8 * MiB)
#define WSRC (128 * MiB)

static int cpus[1024], n_cpus = -1, cpu_node_ = 0;
static char *wsrc;
static volatile uint64_t g_sink;

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void pin(int i) {
    cpu_set_t c; CPU_ZERO(&c); CPU_SET(cpus[i % n_cpus], &c);
    pthread_setaffinity_np(pthread_self(), sizeof c, &c);
}
void *dl_alloc(size_t sz, int node) {
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return NULL;
    unsigned long mask[16] = {0}; mask[node / 64] = 1ul << (node % 64);
    if (mbind(p, sz, MPOL_BIND, mask, 1024, 0)) { munmap(p, sz); return NULL; }
    madvise(p, sz, MADV_HUGEPAGE);
    return p;
}
// Returns the number of CPUs on cpu_node, ordered so physical cores come first (siblings sort after).
int dl_init(int cpu_node) {
    cpu_node_ = cpu_node;
    struct bitmask *b = numa_allocate_cpumask(); numa_node_to_cpus(cpu_node, b);
    int all[1024], n = 0;
    for (unsigned c = 0; c < b->size && n < 1024; c++) if (numa_bitmask_isbitset(b, c)) all[n++] = c;
    n_cpus = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < n; i++) {
            char path[128]; snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", all[i]);
            FILE *f = fopen(path, "r"); int first = all[i];
            if (f) { if (fscanf(f, "%d", &first) != 1) first = all[i]; fclose(f); }
            if ((first == all[i]) == (pass == 0)) cpus[n_cpus++] = all[i];
        }
    wsrc = dl_alloc(WSRC, cpu_node); memset(wsrc, 0x5a, WSRC);
    return n_cpus;
}
int dl_page_node(void *p) { int st = -1; void *pp[1] = {p}; move_pages(0, 1, pp, NULL, &st, 0); return st; }

static void nt_copy(char *dst, const char *src, size_t n) {
    for (size_t i = 0; i < n; i += 256) {
        __m512i a = _mm512_load_si512(src + i), b = _mm512_load_si512(src + i + 64);
        __m512i c = _mm512_load_si512(src + i + 128), d = _mm512_load_si512(src + i + 192);
        _mm512_stream_si512((void *)(dst + i), a); _mm512_stream_si512((void *)(dst + i + 64), b);
        _mm512_stream_si512((void *)(dst + i + 128), c); _mm512_stream_si512((void *)(dst + i + 192), d);
    }
    _mm_sfence();
}
static inline uint64_t touch(const char *p, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; i += 4096) s += p[i];
    return s;
}

// ------------------------------------------------------------ parallel jobs over 32 MiB segments
typedef struct { char *base; size_t len; _Atomic size_t next; int mode, touch; } job_t;  // mode 0 read, 1 NT write
typedef struct { job_t *j; int idx; } arg_t;
static void *worker(void *a_) {
    arg_t *a = a_; job_t *j = a->j; pin(a->idx);
    char *buf = NULL;
    if (j->mode == 0) { buf = numa_alloc_onnode(SEG, cpu_node_); memset(buf, 0, SEG); }
    uint64_t sink = 0;
    for (;;) {
        size_t off0 = atomic_fetch_add(&j->next, SEG); if (off0 >= j->len) break;
        size_t len = j->len - off0 < SEG ? j->len - off0 : SEG; char *src = j->base + off0;
        if (j->mode == 1) { for (size_t o = 0; o < len; o += CHUNK) nt_copy(src + o, wsrc + o % (WSRC - CHUNK), len - o < CHUNK ? len - o : CHUNK); continue; }
        if (j->touch) sink += touch(src, len < WINDOW ? len : WINDOW);
        for (size_t off = 0; off < len; off += CHUNK) {
            size_t c = len - off < CHUNK ? len - off : CHUNK;
            if (j->touch && off + WINDOW < len) { size_t s = off + WINDOW, e = s + CHUNK < len ? s + CHUNK : len; sink += touch(src + s, e - s); }
            memcpy(buf + off, src + off, c);
        }
    }
    g_sink += sink; if (buf) numa_free(buf, SEG);
    return NULL;
}
static double run_job(char *p, size_t len, int threads, int mode, int touch_) {
    job_t j = {.base = p, .len = len, .mode = mode, .touch = touch_}; atomic_store(&j.next, 0);
    pthread_t th[1024]; arg_t a[1024];
    if (threads > n_cpus) threads = n_cpus;
    double t = now_s();
    for (int i = 0; i < threads; i++) { a[i] = (arg_t){&j, i}; pthread_create(&th[i], NULL, worker, &a[i]); }
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    return now_s() - t;  // seconds
}
double dl_read(char *p, size_t len, int threads, int touch_) { return run_job(p, len, threads, 0, touch_); }
double dl_write(char *p, size_t len, int threads) { return run_job(p, len, threads, 1, 0); }

// ------------------------------------------------------------ background touch-ahead for GPU copies
// T threads touch (one load per 4 KiB) consecutive 32 MiB segments of [p, p+len) in order, never more than
// `lead` bytes beyond the consumer position set by dl_ta_consumed(). dl_ta_ready() = contiguous touched prefix.
static struct {
    char *p; size_t len, lead; _Atomic size_t next, consumed; _Atomic int stop;
    _Atomic unsigned char *done; size_t nseg; pthread_t th[1024]; arg_t a[1024]; int T;
} TA;
static void *ta_worker(void *a_) {
    arg_t *a = a_; pin(a->idx); uint64_t sink = 0;
    for (;;) {
        size_t off = atomic_fetch_add(&TA.next, SEG); if (off >= TA.len) break;
        while (!atomic_load(&TA.stop) && off > atomic_load(&TA.consumed) + TA.lead) { struct timespec t = {0, 50000}; nanosleep(&t, NULL); }
        if (atomic_load(&TA.stop)) break;
        size_t l = TA.len - off < SEG ? TA.len - off : SEG;
        sink += touch(TA.p + off, l); atomic_store(&TA.done[off / SEG], 1);
    }
    g_sink += sink; return NULL;
}
void dl_ta_start(char *p, size_t len, int threads, size_t lead) {
    TA.p = p; TA.len = len; TA.lead = lead; atomic_store(&TA.next, 0); atomic_store(&TA.consumed, 0); atomic_store(&TA.stop, 0);
    TA.nseg = (len + SEG - 1) / SEG; TA.done = calloc(TA.nseg, 1); TA.T = threads > n_cpus ? n_cpus : threads;
    for (int i = 0; i < TA.T; i++) { TA.a[i] = (arg_t){NULL, i}; pthread_create(&TA.th[i], NULL, ta_worker, &TA.a[i]); }
}
size_t dl_ta_ready(void) {
    size_t i = 0; while (i < TA.nseg && atomic_load(&TA.done[i])) i++;
    size_t b = i * SEG; return b > TA.len ? TA.len : b;
}
void dl_ta_consumed(size_t b) { atomic_store(&TA.consumed, b); }
void dl_ta_join(void) {
    atomic_store(&TA.stop, 1);
    for (int i = 0; i < TA.T; i++) pthread_join(TA.th[i], NULL);
    free((void *)TA.done); TA.done = NULL;
}
