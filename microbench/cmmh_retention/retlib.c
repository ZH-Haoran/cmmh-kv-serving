// Retention probe: per-4 KiB-block load latency, to tell device-cache hits from NAND misses.
// Builds on devlib.c (allocation on a NUMA node, pinned workers, parallel read/NT-write jobs).
#include "../cmmh_devspeed/devlib.c"

#include <x86intrin.h>

typedef struct { const char *base; size_t nblocks, stride, first, count; size_t off; uint32_t *out; int idx; } lat_arg_t;

static void *lat_worker(void *a_) {
    lat_arg_t *a = a_; pin(a->idx);
    struct timespec t0, t1; uint64_t sink = 0;
    for (size_t i = 0; i < a->count; i++) {
        size_t blk = (a->first + i) * a->stride;
        const volatile char *p = a->base + blk * 4096 + a->off;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        sink += *p;
        _mm_lfence();
        clock_gettime(CLOCK_MONOTONIC, &t1);
        uint64_t ns = (t1.tv_sec - t0.tv_sec) * 1000000000ull + (t1.tv_nsec - t0.tv_nsec);
        a->out[a->first + i] = ns > 0xffffffffu ? 0xffffffffu : (uint32_t)ns;
    }
    g_sink += sink; return NULL;
}

// Samples every `stride`-th 4 KiB block of [p, p+len) at byte `off` within the block (pick an offset
// the warm touch did not load, so the CPU cache cannot answer). out[i] = ns for sample i; returns #samples.
size_t rl_sample(const char *p, size_t len, size_t stride, size_t off, int threads, uint32_t *out) {
    size_t n = len / 4096 / stride;
    if (threads > n_cpus) threads = n_cpus;
    pthread_t th[1024]; lat_arg_t a[1024];
    size_t per = (n + threads - 1) / threads;
    for (int i = 0; i < threads; i++) {
        size_t first = i * per, cnt = first >= n ? 0 : (n - first < per ? n - first : per);
        a[i] = (lat_arg_t){p, len / 4096, stride, first, cnt, off, out, i};
        pthread_create(&th[i], NULL, lat_worker, &a[i]);
    }
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    return n;
}

// Touch every 4 KiB block once (load offset 0), `threads` workers over 32 MiB segments.
typedef struct { char *base; size_t len; _Atomic size_t next; } tjob_t;
typedef struct { tjob_t *j; int idx; } targ_t;
static void *touch_worker(void *a_) {
    targ_t *a = a_; pin(a->idx); uint64_t s = 0;
    for (;;) {
        size_t off = atomic_fetch_add(&a->j->next, SEG); if (off >= a->j->len) break;
        size_t l = a->j->len - off < SEG ? a->j->len - off : SEG;
        s += touch(a->j->base + off, l);
    }
    g_sink += s; return NULL;
}
double rl_touch(char *p, size_t len, int threads) {
    tjob_t j = {.base = p, .len = len}; atomic_store(&j.next, 0);
    if (threads > n_cpus) threads = n_cpus;
    pthread_t th[1024]; targ_t a[1024]; double t = now_s();
    for (int i = 0; i < threads; i++) { a[i] = (targ_t){&j, i}; pthread_create(&th[i], NULL, touch_worker, &a[i]); }
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    return now_s() - t;
}
