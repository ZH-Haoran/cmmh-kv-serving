// M2 v2: read/write interference on CMM-H, trace-driven session model.
//
// Long-lived daemon: allocates and fills the CMM-H regions once, then executes command files dropped into
// <out>/queue/ (processed in name order, moved to <out>/queue/done/). Commands (one line, key=value args):
//   drain     [interval=10] [tol=0.10] [consec=3] [min=900] [look=300] [max=10800]  Step 0: no-trend settle after fill
//   writetest [gib=32] [interval=10] [tol=0.10] [consec=3] [look=300] [max=3600]   write, probe until back at settled
//   run       config=<a|b|b_notouch|c1|c2|d0.25|d0.5> N=<n> [L=<label>] [duration=900] [warmup_max=1200]
//             [speed=1] [tag=x]                                     one measured run (reset first)
//   quit
//
// Session model (per trace session, rounds in order; time compressed by `speed`, threshold on raw tool time):
//   round: acc += new + out; pause starts after out x TPOT; if tool >= T_keep the session is evicted:
//     pause start -> write acc x 32 KiB (+ states) to the log region, acc = 0; resume arrives after `tool`
//     -> FIFO -> at most C resumes in service -> read the session's whole KV region (+ 1 state in c).
//   Last round of a trace session ends it; the slot then starts a new sampled session.
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <immintrin.h>
#include <math.h>
#include <numa.h>
#include <numaif.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define KiB (1024ull)
#define MiB (1024ull * KiB)
#define GiB (1024ull * MiB)
#define CHUNK (1 * MiB)
#define MAXS 2048

// ---------------------------------------------------------------- params
static struct {
    int cmmh_node, cpu_node, threads, writers, max_service;
    size_t window, seg, wseg, kv_per_tok, state;
    double tpot, t_keep, ddr_cap_gib;
    int n_min, n_max, seed;
    double arena_gib, probe_gib, log_gib, stream_gib, pool_gib, min_drain, cache_gib;
    int reset_tries, no_reset_check;
    const char *sessions_file, *prefix_file, *out;
} P = {
    .cmmh_node = 2, .cpu_node = 0, .threads = 32, .writers = 4, .max_service = 4,
    .window = 8 * MiB, .seg = 32 * MiB, .wseg = 8 * MiB, .kv_per_tok = 32 * KiB, .state = 49 * MiB,
    .tpot = 0.020, .t_keep = 5.0, .ddr_cap_gib = 16, .n_min = 32768, .n_max = 262144, .seed = 1,
    .arena_gib = 700, .probe_gib = 64, .log_gib = 64, .stream_gib = 40, .min_drain = 120, .cache_gib = 32,
    .reset_tries = 5, .no_reset_check = 0,
    .sessions_file = "data/tracelab/sessions.txt", .prefix_file = "data/tracelab/prefix_tokens.txt",
    .out = "results/m2v2",
};

// ---------------------------------------------------------------- util
static inline int64_t now_ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000ll + t.tv_nsec;
}
static void sleep_ns(int64_t ns) {
    if (ns <= 0) return;
    struct timespec t = {ns / 1000000000ll, ns % 1000000000ll};
    nanosleep(&t, NULL);
}
static uint64_t rng_next(uint64_t *s) {  // splitmix64
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double rng_u(uint64_t *s) { return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }
static void die(const char *m) { perror(m); exit(1); }
static void pin_cpu(int cpu) {
    cpu_set_t c; CPU_ZERO(&c); CPU_SET(cpu, &c);
    pthread_setaffinity_np(pthread_self(), sizeof c, &c);
}
static int n_cpus_local;
static int cpu_of(int i) {  // i-th CPU of cpu_node
    static int cpus[1024], n = -1;
    if (n < 0) {
        struct bitmask *b = numa_allocate_cpumask(); numa_node_to_cpus(P.cpu_node, b); n = 0;
        for (unsigned c = 0; c < b->size && n < 1024; c++) if (numa_bitmask_isbitset(b, c)) cpus[n++] = c;
        n_cpus_local = n;
    }
    return cpus[i % n];
}
static void *alloc_node(size_t sz, int node) {
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) die("mmap");
    unsigned long mask[16] = {0}; mask[node / 64] = 1ul << (node % 64);
    if (mbind(p, sz, MPOL_BIND, mask, 1024, 0)) die("mbind");
    madvise(p, sz, MADV_HUGEPAGE);
    return p;
}
static void logf_(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void logf_(const char *fmt, ...) {
    char ts[32]; time_t t = time(NULL); strftime(ts, sizeof ts, "%H:%M:%S", localtime(&t));
    fprintf(stderr, "[%s] ", ts);
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap); fputc('\n', stderr);
}

// ---------------------------------------------------------------- copy kernels
static volatile uint64_t g_sink;
static void nt_copy(char *dst, const char *src, size_t n) {
    for (size_t i = 0; i < n; i += 256) {
        __m512i a = _mm512_load_si512(src + i), b = _mm512_load_si512(src + i + 64);
        __m512i c = _mm512_load_si512(src + i + 128), d = _mm512_load_si512(src + i + 192);
        _mm512_stream_si512((void *)(dst + i), a); _mm512_stream_si512((void *)(dst + i + 64), b);
        _mm512_stream_si512((void *)(dst + i + 128), c); _mm512_stream_si512((void *)(dst + i + 192), d);
    }
    _mm_sfence();
}
static inline uint64_t touch(const char *p, size_t n) {  // one load per 4 KiB, independent misses
    uint64_t s = 0;
    for (size_t i = 0; i < n; i += 4096) s += p[i];
    return s;
}

// ---------------------------------------------------------------- regions
static char *arena, *probe_rgn, *log_rgn, *stream_rgn, *pool_rgn, *wsrc;
static size_t arena_sz, probe_sz, log_sz, stream_sz, pool_sz;
#define WSRC (128 * MiB)
static size_t log_cur; static pthread_mutex_t log_m = PTHREAD_MUTEX_INITIALIZER;
static char *log_alloc(size_t len) {  // round-robin over the log region
    if (len > log_sz) len = log_sz;
    pthread_mutex_lock(&log_m);
    if (log_cur + len > log_sz) log_cur = 0;
    char *p = log_rgn + log_cur; log_cur += (len + 4095) / 4096 * 4096;
    pthread_mutex_unlock(&log_m); return p;
}

// ---------------------------------------------------------------- counters
static _Atomic uint64_t c_read, c_write, c_flush;  // CMM-H bytes: resume reads / writer pool / flusher

// ---------------------------------------------------------------- jobs and queues
enum { J_RESUME, J_SYNC };
typedef struct job { _Atomic int remaining; int64_t t_done; int kind, slot; } job_t;
typedef struct { char *src, *dst; size_t len; int touch, count; job_t *job; } task_t;
typedef struct { task_t *a; size_t cap, head, tail; pthread_mutex_t m; pthread_cond_t cv; } queue_t;
static void q_init(queue_t *q) {
    q->cap = 1 << 20; q->a = malloc(q->cap * sizeof(task_t)); q->head = q->tail = 0;
    pthread_mutex_init(&q->m, NULL); pthread_cond_init(&q->cv, NULL);
}
static void q_push(queue_t *q, task_t t) {
    pthread_mutex_lock(&q->m);
    if (q->tail - q->head >= q->cap) { fprintf(stderr, "queue full\n"); exit(1); }
    q->a[q->tail++ % q->cap] = t; pthread_cond_signal(&q->cv); pthread_mutex_unlock(&q->m);
}
static void q_pop(queue_t *q, task_t *t) {
    pthread_mutex_lock(&q->m);
    while (q->head == q->tail) pthread_cond_wait(&q->cv, &q->m);
    *t = q->a[q->head++ % q->cap]; pthread_mutex_unlock(&q->m);
}
static size_t q_len(queue_t *q) {
    pthread_mutex_lock(&q->m); size_t n = q->tail - q->head; pthread_mutex_unlock(&q->m); return n;
}
static queue_t rq, wq;
static _Atomic int w_active;

static job_t *done_list[MAXS * 2]; static int n_done; static pthread_mutex_t done_m = PTHREAD_MUTEX_INITIALIZER;
static void task_finish(job_t *j) {
    if (atomic_fetch_sub(&j->remaining, 1) == 1) {
        j->t_done = now_ns();
        if (j->kind == J_RESUME) { pthread_mutex_lock(&done_m); done_list[n_done++] = j; pthread_mutex_unlock(&done_m); }
    }
}
static void *reader(void *arg) {
    int idx = (int)(intptr_t)arg; pin_cpu(cpu_of(idx));
    char *buf = alloc_node(P.seg, P.cpu_node); memset(buf, 0, P.seg);
    uint64_t sink = 0; task_t t;
    for (;;) {
        q_pop(&rq, &t);
        if (t.touch) sink += touch(t.src, t.len < P.window ? t.len : P.window);
        for (size_t off = 0; off < t.len; off += CHUNK) {
            size_t c = t.len - off < CHUNK ? t.len - off : CHUNK;
            if (t.touch && off + P.window < t.len) {
                size_t a = off + P.window, e = a + CHUNK < t.len ? a + CHUNK : t.len;
                sink += touch(t.src + a, e - a);
            }
            memcpy(buf + off, t.src + off, c);
            if (t.count) atomic_fetch_add_explicit(&c_read, c, memory_order_relaxed);
        }
        task_finish(t.job); g_sink += sink;
    }
    return NULL;
}
static void *writer(void *arg) {
    int idx = (int)(intptr_t)arg; pin_cpu(cpu_of(P.threads + idx)); task_t t;
    for (;;) {
        q_pop(&wq, &t); atomic_fetch_add(&w_active, 1);
        for (size_t off = 0; off < t.len; off += CHUNK) {
            size_t c = t.len - off < CHUNK ? t.len - off : CHUNK;
            nt_copy(t.dst + off, wsrc + (off % (WSRC - CHUNK)), (c + 255) / 256 * 256);
            atomic_fetch_add_explicit(&c_write, c, memory_order_relaxed);
        }
        if (t.job) task_finish(t.job);
        atomic_fetch_sub(&w_active, 1);
    }
    return NULL;
}
static void submit_read(job_t *j, char *p, size_t len, int touch_, int count) {
    for (size_t off = 0; off < len; off += P.seg) {
        size_t c = len - off < P.seg ? len - off : P.seg;
        atomic_fetch_add(&j->remaining, 1);
        q_push(&rq, (task_t){.src = p + off, .len = c, .touch = touch_, .count = count, .job = j});
    }
}
static void submit_write(char *p, size_t len, job_t *j) {
    for (size_t off = 0; off < len; off += P.wseg) {
        size_t c = len - off < P.wseg ? len - off : P.wseg;
        if (j) atomic_fetch_add(&j->remaining, 1);
        q_push(&wq, (task_t){.dst = p + off, .len = c, .job = j});
    }
}
static double sync_read(char *p, size_t len, int touch_) {  // returns GB/s
    job_t j = {0}; j.kind = J_SYNC; atomic_store(&j.remaining, 1);
    int64_t t = now_ns(); submit_read(&j, p, len, touch_, 0); task_finish(&j);
    while (atomic_load(&j.remaining) > 0) sleep_ns(200000);
    return len / ((j.t_done - t) / 1e9) / 1e9;
}
static double sync_write(char *p, size_t len) {
    job_t j = {0}; j.kind = J_SYNC; atomic_store(&j.remaining, 1);
    int64_t t = now_ns(); submit_write(p, len, &j); task_finish(&j);
    while (atomic_load(&j.remaining) > 0) sleep_ns(200000);
    return len / ((j.t_done - t) / 1e9) / 1e9;
}

// ---------------------------------------------------------------- trace
typedef struct { float tool; int out, new_; } round_t;
typedef struct { round_t *r; int n; } trsess_t;
static trsess_t *TS; static int n_ts;
static double *prefix; static size_t n_prefix;
static void load_trace(void) {
    FILE *f = fopen(P.sessions_file, "r"); if (!f) die(P.sessions_file);
    int cap = 8192; TS = malloc(cap * sizeof *TS); char tag[4]; int n;
    while (fscanf(f, "%3s %d", tag, &n) == 2) {
        if (n_ts == cap) TS = realloc(TS, (cap *= 2) * sizeof *TS);
        TS[n_ts].n = n; TS[n_ts].r = malloc(n * sizeof(round_t));
        for (int i = 0; i < n; i++) if (fscanf(f, "%f %d %d", &TS[n_ts].r[i].tool, &TS[n_ts].r[i].out, &TS[n_ts].r[i].new_) != 3) die("trace");
        n_ts++;
    }
    fclose(f);
    f = fopen(P.prefix_file, "r"); if (!f) die(P.prefix_file);
    size_t pc = 1 << 16; prefix = malloc(pc * sizeof *prefix); double v;
    while (fscanf(f, "%lf", &v) == 1) { if (n_prefix == pc) prefix = realloc(prefix, (pc *= 2) * sizeof *prefix); prefix[n_prefix++] = v; }
    fclose(f);
    logf_("trace: %d sessions, %zu prefix samples", n_ts, n_prefix);
}

// ---------------------------------------------------------------- arena allocator (first fit, 2 MiB units)
typedef struct { size_t off, len; } ext_t;
static ext_t fr[MAXS * 4]; static int n_fr;
static void arena_reset(void) { n_fr = 1; fr[0] = (ext_t){0, arena_sz}; }
static long arena_alloc(size_t len) {
    for (int i = 0; i < n_fr; i++) if (fr[i].len >= len) {
        size_t off = fr[i].off; fr[i].off += len; fr[i].len -= len;
        if (!fr[i].len) { memmove(&fr[i], &fr[i + 1], (n_fr - i - 1) * sizeof *fr); n_fr--; }
        return (long)off;
    }
    return -1;
}
static void arena_free(size_t off, size_t len) {
    int i = 0; while (i < n_fr && fr[i].off < off) i++;
    memmove(&fr[i + 1], &fr[i], (n_fr - i) * sizeof *fr); fr[i] = (ext_t){off, len}; n_fr++;
    if (i + 1 < n_fr && fr[i].off + fr[i].len == fr[i + 1].off) { fr[i].len += fr[i + 1].len; memmove(&fr[i + 1], &fr[i + 2], (n_fr - i - 2) * sizeof *fr); n_fr--; }
    if (i > 0 && fr[i - 1].off + fr[i - 1].len == fr[i].off) { fr[i - 1].len += fr[i].len; memmove(&fr[i], &fr[i + 1], (n_fr - i - 1) * sizeof *fr); n_fr--; }
}

// ---------------------------------------------------------------- sessions
enum { EV_ROUND, EV_PAUSE, EV_ARRIVE, ST_QUEUED, ST_SERVICE };
typedef struct {
    int tr, r, st; int64_t next_t;
    size_t kv_off, kv_bytes; int64_t acc_tok;
    int64_t t_arrive, t_start; uint64_t w_start, unflushed;
    int resumes;               // per slot, across replaced sessions
    int64_t pending;           // (d) unflushed delta bytes
    int64_t next_resume;       // (d) oracle
    job_t job;
} sess_t;
static sess_t S[MAXS];
static int NS;
typedef struct { char name[16]; int write_kv, touch, ckpt, flush; double flush_gbs; } conf_t;
static conf_t parse_conf(const char *s, int *ok) {
    conf_t c = {0}; snprintf(c.name, sizeof c.name, "%s", s); c.touch = 1; *ok = 1;
    if (!strcmp(s, "a")) {}
    else if (!strcmp(s, "b")) c.write_kv = 1;
    else if (!strcmp(s, "b_notouch")) { c.write_kv = 1; c.touch = 0; }
    else if (s[0] == 'c' && atoi(s + 1) > 0) { c.write_kv = 1; c.ckpt = atoi(s + 1); }
    else if (s[0] == 'd' && atof(s + 1) > 0) { c.flush = 1; c.flush_gbs = atof(s + 1); }
    else *ok = 0;
    return c;
}

// ---------------------------------------------------------------- flusher (d)
static pthread_mutex_t sm = PTHREAD_MUTEX_INITIALIZER;  // guards pending/next_resume/orphan/ddr
static int64_t ddr_buffered, orphan_pending;
static _Atomic int in_service, flush_on;
static _Atomic uint64_t forced_bytes;
static double flush_gbs;
static void *flusher(void *arg) {
    (void)arg; pin_cpu(cpu_of(P.threads + P.writers));
    int64_t cap = (int64_t)(P.ddr_cap_gib * GiB);
    for (;;) {
        if (!atomic_load(&flush_on)) { sleep_ns(1000000); continue; }
        int64_t t0 = now_ns();
        pthread_mutex_lock(&sm);
        int forced = ddr_buffered > cap, ok = forced || atomic_load(&in_service) == 0;
        size_t c = 0;
        if (ok && ddr_buffered > 0) {
            if (orphan_pending > 0) { c = orphan_pending < (int64_t)CHUNK ? orphan_pending : CHUNK; orphan_pending -= c; }
            else {
                int best = -1;
                for (int i = 0; i < NS; i++) if (S[i].pending > 0 && (best < 0 || S[i].next_resume > S[best].next_resume)) best = i;
                if (best >= 0) { c = S[best].pending < (int64_t)CHUNK ? S[best].pending : CHUNK; S[best].pending -= c; }
            }
            ddr_buffered -= c;
        }
        pthread_mutex_unlock(&sm);
        if (!c) { sleep_ns(500000); continue; }
        nt_copy(log_alloc(CHUNK), wsrc, CHUNK);
        atomic_fetch_add(&c_flush, c);
        if (forced) atomic_fetch_add(&forced_bytes, c);
        sleep_ns(t0 + (int64_t)(c / (flush_gbs * 1e9) * 1e9) - now_ns());
    }
    return NULL;
}

// ---------------------------------------------------------------- outputs
static FILE *f_res, *f_runs, *f_ts, *f_probe;
static char meta_runs[1 << 20]; static size_t meta_len;
static void write_meta(const char *entry) {
    if (entry) meta_len += snprintf(meta_runs + meta_len, sizeof meta_runs - meta_len, "%s%s", meta_len ? ",\n    " : "", entry);
    char path[600], launch[1 << 16] = "null"; snprintf(path, sizeof path, "%s/meta_launch.json", P.out);
    FILE *f = fopen(path, "r"); if (f) { size_t n = fread(launch, 1, sizeof launch - 1, f); launch[n] = 0; fclose(f); }
    snprintf(path, sizeof path, "%s/meta.json", P.out); f = fopen(path, "w"); if (!f) return;
    fprintf(f, "{\n  \"launch\": %s,\n  \"runs\": [\n    %s\n  ]\n}\n", launch, meta_runs); fclose(f);
}
static void shell1(const char *cmd, char *out, size_t n) {
    out[0] = 0; FILE *p = popen(cmd, "r"); if (!p) return;
    if (fgets(out, n, p)) out[strcspn(out, "\n")] = 0; pclose(p);
}

// ---------------------------------------------------------------- probes / drain
static double settled = 0, drain_s = 0;
static size_t cold_cur;  // Step-0 cold cursor over the arena (1 GiB steps, never read since the fill)
static int probe_slot;  // probe-area slots are used once each, never re-read
static int halted;      // set when a reset check fails; later runs are refused
static int probe_unit = 1;  // GiB per probe (drain/writetest/reset); set by `unit=` on drain
static double probe_cold(const char *phase, double t_rel) {
    size_t u = (size_t)probe_unit * GiB;
    char *base = pool_sz ? pool_rgn : arena; size_t bsz = pool_sz ? pool_sz : arena_sz;  // never-read probe pool if given
    if (cold_cur + u > bsz) { cold_cur = 0; logf_("  NOTE: cold probe cursor wrapped; later probes re-read %s regions last read >= %zu GiB of probes ago", pool_sz ? "pool" : "arena", bsz / GiB); }
    char *p = base + cold_cur; cold_cur += u;
    double g = sync_read(p, u, 1);
    fprintf(f_probe, "%s,%.1f,%.3f\n", phase, t_rel, g); fflush(f_probe); return g;
}
static double probe_slot_read(const char *phase, double t_rel) {  // < 0: no fresh slot left
    if (probe_slot + probe_unit > (int)(probe_sz / GiB)) return -1;
    char *p = probe_rgn + (size_t)probe_slot * GiB; probe_slot += probe_unit;
    double g = sync_read(p, (size_t)probe_unit * GiB, 1);
    fprintf(f_probe, "%s,%.1f,%.3f\n", phase, t_rel, g); fflush(f_probe); return g;
}
static double argd(char **kv, int n, const char *k, double d) {
    size_t l = strlen(k);
    for (int i = 0; i < n; i++) if (!strncmp(kv[i], k, l) && kv[i][l] == '=') return atof(kv[i] + l + 1);
    return d;
}
static const char *args(char **kv, int n, const char *k, const char *d) {
    size_t l = strlen(k);
    for (int i = 0; i < n; i++) if (!strncmp(kv[i], k, l) && kv[i][l] == '=') return kv[i] + l + 1;
    return d;
}
// No-trend settle. Probe a fresh cold 1 GiB every `interval` s. Settled at probe k when
//   t_k >= min_s, the last `consec` probes are within tol of each other, and their mean is within tol of the mean of
//   the `consec` probes ending `look_s` earlier (and within tol of `ref` if ref > 0).
// *t_settle = t_k; *t_band = start of the final run of probes that are all within tol of the settled mean
// (drain time / recovery time). Times are relative to t0_ns. Returns the settled mean, or 0 if not settled by max_s.
#define MAXP 8192
static double settle(const char *phase, int64_t t0_ns, double interval, double tol, int consec, double min_s, double look_s,
                     double max_s, double ref, double *t_settle, double *t_band) {
    static double T[MAXP], G[MAXP]; int n = 0;
    for (;;) {
        int64_t tp = now_ns(); double t_rel = (tp - t0_ns) / 1e9;
        double g = probe_cold(phase, t_rel);
        T[n] = t_rel; G[n] = g; n++;
        logf_("  %s t=%.0fs cold 1 GiB %.2f GB/s", phase, t_rel, g);
        int k = n - 1;
        if (n >= consec && t_rel >= min_s) {
            double lo = 1e9, hi = 0, now_m = 0;
            for (int i = k - consec + 1; i <= k; i++) { lo = fmin(lo, G[i]); hi = fmax(hi, G[i]); now_m += G[i] / consec; }
            int j = -1; for (int i = k; i >= 0; i--) if (T[i] <= t_rel - look_s) { j = i; break; }
            if (hi <= lo * (1 + tol) && j >= consec - 1) {
                double prev_m = 0; for (int i = j - consec + 1; i <= j; i++) prev_m += G[i] / consec;
                int ok = fabs(now_m - prev_m) <= tol * prev_m;
                if (ref > 0) ok = ok && fabs(now_m - ref) <= tol * ref;
                logf_("  %s check: last %d mean %.2f, %.0fs earlier %.2f -> %s", phase, consec, now_m, look_s, prev_m, ok ? "settled" : "not yet");
                if (ok) {
                    double m = ref > 0 ? ref : now_m; int i = k;
                    while (i > 0 && fabs(G[i - 1] - m) <= tol * m) i--;
                    *t_settle = t_rel; *t_band = T[i]; return now_m;
                }
            }
        }
        if (t_rel > max_s || n >= MAXP) { *t_settle = -1; *t_band = -1; return 0; }
        sleep_ns(tp + (int64_t)(interval * 1e9) - now_ns());
    }
}
// diag: read `slots` fresh probe-area slots (cold, never read) in one call with T touch-ahead threads, for each T.
typedef struct { char *base; size_t len; _Atomic size_t *next; int cpu, touch; } dg_t;
static void *diag_thread(void *a) {
    dg_t *x = a; pin_cpu(x->cpu); char *buf = alloc_node(P.seg, P.cpu_node); memset(buf, 0, P.seg); uint64_t sink = 0;
    for (;;) {
        size_t off0 = atomic_fetch_add(x->next, P.seg); if (off0 >= x->len) break;
        size_t len = x->len - off0 < P.seg ? x->len - off0 : P.seg; char *src = x->base + off0;
        if (x->touch) sink += touch(src, len < P.window ? len : P.window);
        for (size_t off = 0; off < len; off += CHUNK) {
            if (x->touch && off + P.window < len) { size_t a = off + P.window, e = a + CHUNK < len ? a + CHUNK : len; sink += touch(src + a, e - a); }
            memcpy(buf + off, src + off, CHUNK);
        }
    }
    g_sink += sink; munmap(buf, P.seg); return NULL;
}
static void cmd_diag(char **kv, int n) {
    int slots = (int)argd(kv, n, "slots", 8), touch_ = (int)argd(kv, n, "touch", 1);
    const char *tl = args(kv, n, "threads", "16,32,64,86");
    if ((int)argd(kv, n, "flush", 0)) {  // evict: read the whole arena (flush region) once
        double g = sync_read(arena, arena_sz, 1);
        logf_("diag: flush read of the %.0f GiB arena at %.2f GB/s", arena_sz / (double)GiB, g);
        fprintf(f_probe, "diag_flush_%.0fGiB,0,%.3f\n", arena_sz / (double)GiB, g); fflush(f_probe);
    }
    char buf[128]; snprintf(buf, sizeof buf, "%s", tl);
    char e[2048]; size_t el = snprintf(e, sizeof e, "{\"cmd\": \"diag\", \"slots_gib\": %d, \"touch\": %d, \"results\": [", slots, touch_);
    int first = 1;
    for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) {
        int T = atoi(t); if (T < 1 || T > n_cpus_local) { logf_("diag: bad thread count %d", T); continue; }
        if (probe_slot + slots > (int)(probe_sz / GiB)) { logf_("diag: out of fresh probe slots"); break; }
        char *base = probe_rgn + (size_t)probe_slot * GiB; size_t len = (size_t)slots * GiB; int s0 = probe_slot; probe_slot += slots;
        _Atomic size_t next = 0; pthread_t th[1024]; dg_t a[1024];
        int64_t t0 = now_ns();
        for (int i = 0; i < T; i++) { a[i] = (dg_t){base, len, &next, cpu_of(i), touch_}; pthread_create(&th[i], NULL, diag_thread, &a[i]); }
        for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
        double g = len / ((now_ns() - t0) / 1e9) / 1e9;
        logf_("diag: %d threads, %d GiB cold (slots %d-%d), touch=%d: %.2f GB/s", T, slots, s0, probe_slot - 1, touch_, g);
        fprintf(f_probe, "diag_T%d_%dGiB,0,%.3f\n", T, slots, g); fflush(f_probe);
        el += snprintf(e + el, sizeof e - el, "%s{\"threads\": %d, \"gbs\": %.3f, \"first_slot\": %d}", first ? "" : ", ", T, g, s0); first = 0;
        sleep_ns(10000000000ll);
    }
    snprintf(e + el, sizeof e - el, "]}"); write_meta(e);
}
static int64_t fill_end_ns;
static double wt_recover_s = -1;  // from the 32 GiB write test; drives the reset wait
static void cmd_drain(char **kv, int n) {
    double iv = argd(kv, n, "interval", 10), tol = argd(kv, n, "tol", 0.10), mx = argd(kv, n, "max", 10800);
    double mn = argd(kv, n, "min", 900), lk = argd(kv, n, "look", 300);
    int consec = (int)argd(kv, n, "consec", 3);
    probe_unit = (int)argd(kv, n, "unit", probe_unit);
    logf_("drain: probe unit %d GiB", probe_unit);
    double ts, tb; double g = settle("drain", fill_end_ns, iv, tol, consec, mn, lk, mx, 0, &ts, &tb);
    if (ts < 0) {
        halted = 1; logf_("drain: NOT settled within %.0fs after the fill; halting (no runs)", mx);
        char e[256]; snprintf(e, sizeof e, "{\"cmd\": \"drain\", \"status\": \"not_settled\", \"max_s\": %.0f}", mx); write_meta(e); return;
    }
    settled = g; drain_s = tb;
    logf_("drain: settled cold read %.2f GB/s; inside the band from t=%.0fs after the fill end; criterion met at t=%.0fs", settled, tb, ts);
    char e[512]; snprintf(e, sizeof e, "{\"cmd\": \"drain\", \"probe_unit_gib\": %d, \"settled_gbs\": %.3f, \"drain_s\": %.0f, \"criterion_met_s\": %.0f, \"t0\": \"fill end\", "
                          "\"interval_s\": %.0f, \"tol\": %.2f, \"consec\": %d, \"min_s\": %.0f, \"look_s\": %.0f}",
                          probe_unit, settled, drain_s, ts, iv, tol, consec, mn, lk);
    write_meta(e);
}
static void cmd_writetest(char **kv, int n) {
    double gib = argd(kv, n, "gib", 32), iv = argd(kv, n, "interval", 10), tol = argd(kv, n, "tol", 0.10), mx = argd(kv, n, "max", 3600);
    double lk = argd(kv, n, "look", 300), mn = argd(kv, n, "min", lk);
    int consec = (int)argd(kv, n, "consec", 3);
    if (settled <= 0 || halted) { logf_("writetest: no settled drain value; skipped"); return; }
    int to_arena = !strcmp(args(kv, n, "target", "log"), "arena");
    size_t cap = to_arena ? arena_sz : log_sz, len = (size_t)(gib * GiB); if (len > cap) len = cap;
    log_cur = 0;
    probe_unit = (int)argd(kv, n, "unit", probe_unit);
    double wg = sync_write(to_arena ? arena : log_rgn, len);
    int64_t t0 = now_ns();
    logf_("writetest: wrote %.0f GiB at %.2f GB/s", len / (double)GiB, wg);
    double ts, tb; double g = settle("writetest", t0, iv, tol, consec, mn, lk, mx, settled, &ts, &tb);
    if (ts < 0) {
        halted = 1; logf_("writetest: NOT recovered to %.2f GB/s within %.0fs; halting (no runs)", settled, mx);
        char e[256]; snprintf(e, sizeof e, "{\"cmd\": \"writetest\", \"status\": \"not_recovered\", \"max_s\": %.0f}", mx); write_meta(e); return;
    }
    wt_recover_s = tb;
    logf_("writetest: back within %.0f%% of %.2f GB/s from t=%.0fs after the writes; criterion met at t=%.0fs (%.2f GB/s)",
          tol * 100, settled, tb, ts, g);
    char e[512]; snprintf(e, sizeof e, "{\"cmd\": \"writetest\", \"gib\": %.0f, \"write_gbs\": %.3f, \"recover_s\": %.0f, \"criterion_met_s\": %.0f, "
                          "\"settled_gbs\": %.3f, \"min_s\": %.0f, \"look_s\": %.0f}",
                          len / (double)GiB, wg, tb, ts, settled, mn, lk);
    write_meta(e);
}

// device reset: wait -> stream (stream region, then log; >= 3x device cache) -> probe one fresh probe-area slot.
// The probe slot lies outside the arena, the log and the stream, and has not been read since the fill.
// Retry (wait 30 s, stream again, fresh slot) up to reset_tries; returns 0 if the check never passed.
static int device_reset(double drain_wait, double *probe_g, int *tries, double *reset_s) {
    int64_t t = now_ns(); *tries = 0; *probe_g = 0;
    for (;;) {
        double w = *tries ? 30 : drain_wait;
        logf_("  reset: wait %.0fs", w); sleep_ns((int64_t)(w * 1e9));
        double g1 = sync_read(stream_rgn, stream_sz, 1), g2 = sync_read(log_rgn, log_sz, 1);
        logf_("  reset: streamed %.0f GiB (stream %.2f / log %.2f GB/s)", (stream_sz + log_sz) / (double)GiB, g1, g2);
        double g = probe_slot_read("reset", (now_ns() - t) / 1e9); (*tries)++; *probe_g = g;
        if (g < 0) { logf_("  reset: FAILED, no fresh probe slot left"); break; }
        int ok = fabs(g - settled) <= 0.10 * settled;
        logf_("  reset: probe slot %d %.2f GB/s vs settled %.2f -> %s", probe_slot - 1, g, settled, ok ? "ok" : "outside 10%");
        if (ok || P.no_reset_check) { *reset_s = (now_ns() - t) / 1e9; return 1; }
        if (*tries >= P.reset_tries) { logf_("  reset: FAILED after %d probes", *tries); break; }
    }
    *reset_s = (now_ns() - t) / 1e9; return 0;
}

// ---------------------------------------------------------------- run
static uint64_t run_rng;
static int alloc_fail;
static size_t live_kv;
static void start_session(sess_t *s, int64_t t) {
    for (int tries = 0;; tries++) {
        int tr = rng_next(&run_rng) % n_ts;
        double n = prefix[rng_next(&run_rng) % n_prefix];
        n = n < P.n_min ? P.n_min : n > P.n_max ? P.n_max : n;
        size_t b = ((size_t)(n * P.kv_per_tok) + 2 * MiB - 1) / (2 * MiB) * (2 * MiB);
        long off = arena_alloc(b);
        if (off < 0) { alloc_fail++; if (tries > 1000) { logf_("arena exhausted"); exit(1); } continue; }
        s->tr = tr; s->r = 0; s->kv_off = off; s->kv_bytes = b; s->acc_tok = 0;
        s->st = EV_ROUND; s->next_t = t; live_kv += b;
        return;
    }
}
static void end_session(sess_t *s) {
    arena_free(s->kv_off, s->kv_bytes); live_kv -= s->kv_bytes;
    pthread_mutex_lock(&sm); orphan_pending += s->pending; s->pending = 0; pthread_mutex_unlock(&sm);
}
static double SPEED = 1;
static int64_t dur_ns(double s) { return (int64_t)(s / SPEED * 1e9); }
static int64_t oracle_next_resume(sess_t *s, int64_t now) {  // assumes no I/O delay
    if (s->st == ST_QUEUED || s->st == ST_SERVICE) return now;
    if (s->st == EV_ARRIVE) return s->next_t;
    trsess_t *T = &TS[s->tr];
    if (s->st == EV_PAUSE) return s->next_t + dur_ns(T->r[s->r - 1].tool);
    int64_t t = s->next_t;
    for (int r = s->r; r < T->n; r++) {
        int64_t tp = t + dur_ns(T->r[r].out * P.tpot);
        if (r == T->n - 1) return INT64_MAX;
        if (T->r[r].tool >= P.t_keep) return tp + dur_ns(T->r[r].tool);
        t = tp + dur_ns(T->r[r].tool);
    }
    return INT64_MAX;
}
static int run_exists(const char *id) {
    char path[600], line[1024]; snprintf(path, sizeof path, "%s/runs.csv", P.out);
    FILE *f = fopen(path, "r"); if (!f) return 0; size_t l = strlen(id); int hit = 0;
    while (fgets(line, sizeof line, f)) if (!strncmp(line, id, l) && line[l] == ',') hit = 1;
    fclose(f); return hit;
}
static void cmd_run(char **kv, int n) {
    int ok; conf_t C = parse_conf(args(kv, n, "config", "a"), &ok);
    if (!ok) { logf_("run: bad config"); return; }
    int N = (int)argd(kv, n, "N", 16);
    const char *L = args(kv, n, "L", "na"), *tag = args(kv, n, "tag", "");
    double duration = argd(kv, n, "duration", 900), warm_max = argd(kv, n, "warmup_max", 1200);
    SPEED = argd(kv, n, "speed", 1);
    if (N < 1 || N > MAXS) { logf_("run: bad N"); return; }
    char id[160]; snprintf(id, sizeof id, "%s_L%s_N%d%s%s", C.name, L, N, tag[0] ? "_" : "", tag);
    if (run_exists(id)) { logf_("skip %s (exists)", id); return; }
    if (halted) { logf_("skip %s: halted after a failed reset check", id); return; }
    if (stream_sz + log_sz < 3 * P.cache_gib * GiB && !P.no_reset_check) {
        logf_("skip %s: reset stream %.0f GiB < 3x device cache (%.0f GiB)", id, (stream_sz + log_sz) / (double)GiB, 3 * P.cache_gib); return;
    }
    if (settled <= 0 || wt_recover_s < 0) { logf_("skip %s: drain and writetest must both succeed first", id); return; }
    logf_("=== run %s (speed %.2f)", id, SPEED);
    char describe[128], sgdesc[128], host[128];
    shell1("git describe --always --dirty 2>/dev/null", describe, sizeof describe);
    shell1("git -C third_party/sglang describe --always --dirty 2>/dev/null", sgdesc, sizeof sgdesc);
    gethostname(host, sizeof host);

    double probe_g; int tries; double reset_s;
    if (!device_reset(fmax(wt_recover_s, P.min_drain), &probe_g, &tries, &reset_s)) {
        halted = 1;
        char e[512]; snprintf(e, sizeof e, "{\"cmd\": \"run\", \"run_id\": \"%s\", \"status\": \"reset_check_failed\", \"last_probe_gbs\": %.3f, \"tries\": %d, \"settled_gbs\": %.3f, \"host\": \"%s\", \"repo_describe\": \"%s\"}",
                              id, probe_g, tries, settled, host, describe);
        write_meta(e); logf_("HALTED: reset check failed before %s; not running it or any later run", id); return;
    }

    run_rng = 0x5eedull + (uint64_t)P.seed * 1000003 + (uint64_t)N * 7919;  // same sessions across configs at a given N
    arena_reset(); alloc_fail = 0; live_kv = 0; NS = N; log_cur = 0;
    pthread_mutex_lock(&sm); ddr_buffered = 0; orphan_pending = 0; pthread_mutex_unlock(&sm);
    atomic_store(&forced_bytes, 0); atomic_store(&in_service, 0);
    flush_gbs = C.flush_gbs;
    int64_t start = now_ns();
    for (int i = 0; i < N; i++) { memset(&S[i], 0, sizeof S[i]); start_session(&S[i], start + (int64_t)(rng_u(&run_rng) * 60e9 / SPEED)); }
    atomic_store(&flush_on, C.flush);

    static int fifo[MAXS]; int fh = 0, ft = 0;  // ring of slot ids
    size_t rec_cap = 1 << 16, n_rec = 0;
    struct rec { int s; int64_t arr, st, end; size_t bytes; double wgbs; uint64_t unfl; } *recs = malloc(rec_cap * sizeof *recs);
    int64_t t0 = 0, tend = 0, next_ts = 0; int warm_capped = 0, stopping = 0;
    uint64_t r0 = 0, w0 = 0, f0 = 0, r1 = 0, w1 = 0, f1 = 0, lr = 0, lw = 0, lf = 0, unfl_bytes = 0, offered = 0;
    int64_t ddr_peak = 0; double live_sum = 0; int live_n = 0; size_t live_peak = 0;

    for (;;) {
        int64_t now = now_ns();
        if (!t0) {  // warm-up ends when every slot has resumed once (or at warmup_max)
            int left = 0; for (int i = 0; i < N; i++) left += S[i].resumes == 0;
            int cap = (now - start) / 1e9 > warm_max;
            if (!left || cap) {
                warm_capped = left > 0; t0 = now; tend = t0 + (int64_t)(duration * 1e9); next_ts = t0 + 1000000000ll;
                r0 = lr = atomic_load(&c_read); w0 = lw = atomic_load(&c_write); f0 = lf = atomic_load(&c_flush);
                atomic_store(&forced_bytes, 0); unfl_bytes = 0;
                pthread_mutex_lock(&sm); ddr_peak = ddr_buffered; pthread_mutex_unlock(&sm);
                logf_("  warm-up %.0fs (%d slots never resumed%s), measuring %.0fs", (t0 - start) / 1e9, left, cap ? ", capped" : "", duration);
            }
        }
        if (t0 && now >= tend && !stopping) { stopping = 1; r1 = atomic_load(&c_read); w1 = atomic_load(&c_write); f1 = atomic_load(&c_flush); }
        // completions
        static job_t *dl[MAXS * 2];
        pthread_mutex_lock(&done_m); int nd = n_done; memcpy(dl, done_list, nd * sizeof *dl); n_done = 0; pthread_mutex_unlock(&done_m);
        for (int k = 0; k < nd; k++) {
            sess_t *s = &S[dl[k]->slot]; int64_t te = dl[k]->t_done;
            uint64_t wnow = atomic_load(&c_write) + atomic_load(&c_flush);
            double svc = (te - s->t_start) / 1e9;
            if (t0 && s->t_arrive >= t0 && s->t_arrive < tend) {
                if (n_rec == rec_cap) recs = realloc(recs, (rec_cap *= 2) * sizeof *recs);
                size_t by = s->kv_bytes + (C.ckpt ? P.state : 0);
                recs[n_rec++] = (struct rec){(int)(s - S), s->t_arrive, s->t_start, te, by, svc > 0 ? (wnow - s->w_start) / svc / 1e9 : 0, s->unflushed};
            }
            s->resumes++; atomic_fetch_sub(&in_service, 1);
            s->st = EV_ROUND; s->next_t = te;
        }
        // session events
        for (int i = 0; i < N; i++) {
            sess_t *s = &S[i];
            while (s->st <= EV_ARRIVE && s->next_t <= now && !(stopping && s->st == EV_ARRIVE)) {
                trsess_t *T = &TS[s->tr]; int64_t t = s->next_t;
                if (s->st == EV_ROUND) {
                    if (s->r >= T->n) { end_session(s); start_session(s, t); continue; }
                    round_t *R = &T->r[s->r];
                    s->acc_tok += R->new_ + R->out;
                    int64_t tp = t + dur_ns(R->out * P.tpot);
                    int last = s->r == T->n - 1; s->r++;
                    if (last) { s->next_t = tp; s->st = EV_ROUND; }                        // session ends at pause start
                    else if (R->tool >= P.t_keep) { s->next_t = tp; s->st = EV_PAUSE; }
                    else { s->next_t = tp + dur_ns(R->tool); s->st = EV_ROUND; }
                } else if (s->st == EV_PAUSE) {
                    size_t delta = (size_t)s->acc_tok * P.kv_per_tok; s->acc_tok = 0;
                    if (C.write_kv && delta && !stopping) submit_write(log_alloc(delta), delta, NULL);
                    for (int c = 0; c < C.ckpt && !stopping; c++) submit_write(log_alloc(P.state), P.state, NULL);
                    if (C.flush && delta) {
                        pthread_mutex_lock(&sm); s->pending += delta; ddr_buffered += delta;
                        if (ddr_buffered > ddr_peak) ddr_peak = ddr_buffered;
                        pthread_mutex_unlock(&sm);
                    }
                    s->next_t = t + dur_ns(T->r[s->r - 1].tool); s->st = EV_ARRIVE;
                } else {  // EV_ARRIVE
                    s->t_arrive = t; s->st = ST_QUEUED; fifo[ft++ % MAXS] = i;
                    if (t0 && t >= t0 && t < tend) offered += s->kv_bytes + (C.ckpt ? P.state : 0);
                }
            }
        }
        // dispatch (FIFO, at most max_service in service)
        while (!stopping && atomic_load(&in_service) < P.max_service && fh != ft) {
            int i = fifo[fh++ % MAXS]; sess_t *s = &S[i];
            s->t_start = now_ns(); s->w_start = atomic_load(&c_write) + atomic_load(&c_flush);
            pthread_mutex_lock(&sm); s->unflushed = s->pending > 0 ? s->pending : 0; pthread_mutex_unlock(&sm);
            if (t0 && s->t_arrive >= t0 && s->t_arrive < tend) unfl_bytes += s->unflushed;
            job_t *j = &s->job; memset(j, 0, sizeof *j); j->kind = J_RESUME; j->slot = i; atomic_store(&j->remaining, 1);
            atomic_fetch_add(&in_service, 1); s->st = ST_SERVICE;
            submit_read(j, arena + s->kv_off, s->kv_bytes, C.touch, 1);
            if (C.ckpt) submit_read(j, log_alloc(P.state), P.state, C.touch, 1);  // one state read back
            task_finish(j);
        }
        if (stopping) {  // drop queued resumes
            while (fh != ft) { S[fifo[fh++ % MAXS]].st = EV_ROUND; }
        }
        // oracle for the flusher
        if (C.flush) {
            pthread_mutex_lock(&sm);
            for (int i = 0; i < N; i++) S[i].next_resume = oracle_next_resume(&S[i], now);
            if (ddr_buffered > ddr_peak) ddr_peak = ddr_buffered;
            pthread_mutex_unlock(&sm);
        }
        // timeseries
        if (t0 && now >= next_ts && now < tend + 1000000000ll) {
            uint64_t r = atomic_load(&c_read), w = atomic_load(&c_write), f = atomic_load(&c_flush);
            pthread_mutex_lock(&sm); int64_t d = ddr_buffered; pthread_mutex_unlock(&sm);
            fprintf(f_ts, "%s,%.0f,%lu,%lu,%lu,%ld,%d,%d,%zu,%zu\n", id, (next_ts - t0) / 1e9, r - lr, w - lw, f - lf, d,
                    atomic_load(&in_service), (ft - fh), q_len(&wq), live_kv);
            lr = r; lw = w; lf = f; next_ts += 1000000000ll;
            live_sum += live_kv; live_n++; if (live_kv > live_peak) live_peak = live_kv;
        }
        if (stopping && atomic_load(&in_service) == 0 && !q_len(&wq) && !atomic_load(&w_active)) break;
        sleep_ns(200000);
    }
    atomic_store(&flush_on, 0);
    double dur = (tend - t0) / 1e9;
    uint64_t rb = r1 - r0, wb = w1 - w0, fb = f1 - f0;
    for (size_t k = 0; k < n_rec; k++) {
        struct rec *x = &recs[k];
        fprintf(f_res, "%s,%s,%s,%d,0,%d,%.3f,%.3f,%.3f,%zu,%.3f,%.3f,%.3f,%lu\n", id, C.name, L, N, x->s,
                (x->arr - t0) / 1e9, (x->st - t0) / 1e9, (x->end - t0) / 1e9, x->bytes,
                (x->st - x->arr) / 1e6, (x->end - x->st) / 1e6, x->wgbs, x->unfl);
    }
    fflush(f_res); fflush(f_ts);
    double live_mean = live_n ? live_sum / live_n / GiB : 0;
    fprintf(f_runs, "%s,%s,%s,%d,%.2f,%.1f,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%.3f,%.3f,%d,%.3f,%d\n",
            id, C.name, L, N, SPEED, dur, n_rec, offered / dur / 1e9, rb / dur / 1e9, (wb + fb) / dur / 1e9,
            (wb + fb) / (double)GiB, atomic_load(&forced_bytes) / (double)GiB, unfl_bytes / (double)GiB,
            ddr_peak / (double)GiB, live_mean, live_mean + log_sz / (double)GiB, live_peak / (double)GiB,
            (t0 - start) / 1e9, reset_s, warm_capped, live_mean / N, probe_g, tries, settled, alloc_fail);
    fflush(f_runs);
    logf_("  %zu resumes, offered %.2f GB/s, read %.2f GB/s, write %.3f GB/s (flush %.3f), forced %.2f GiB, unflushed-read %.2f GiB, DDR peak %.1f GiB, live KV %.0f GiB",
          n_rec, offered / dur / 1e9, rb / dur / 1e9, (wb + fb) / dur / 1e9, fb / dur / 1e9, atomic_load(&forced_bytes) / (double)GiB,
          unfl_bytes / (double)GiB, ddr_peak / (double)GiB, live_mean);
    char e[1024];
    snprintf(e, sizeof e, "{\"cmd\": \"run\", \"run_id\": \"%s\", \"config\": \"%s\", \"L\": \"%s\", \"N\": %d, \"speed\": %.2f, \"duration_s\": %.0f, "
             "\"warmup_max_s\": %.0f, \"host\": \"%s\", \"repo_describe\": \"%s\", \"sglang_describe\": \"%s\", \"seed\": %d, "
             "\"tpot_s\": %.3f, \"t_keep_s\": %.1f, \"threads\": %d, \"writers\": %d, \"max_service\": %d, \"touch\": %d, \"ddr_cap_gib\": %.0f, "
             "\"reset_probe_gbs\": %.3f, \"reset_tries\": %d, \"probe_slot\": %d, \"reset_check_bypassed\": %d}",
             id, C.name, L, N, SPEED, duration, warm_max, host, describe, sgdesc, P.seed, P.tpot, P.t_keep, P.threads, P.writers,
             P.max_service, C.touch, P.ddr_cap_gib, probe_g, tries, probe_slot - 1, P.no_reset_check);
    write_meta(e);
    free(recs);
}

// ---------------------------------------------------------------- populate
typedef struct { char *p; size_t n; int cpu; } pop_t;
static void *pop_thread(void *a) {
    pop_t *x = a; pin_cpu(x->cpu);
    for (size_t off = 0; off < x->n; off += CHUNK) nt_copy(x->p + off, wsrc, CHUNK);
    return NULL;
}
static void populate(char *p, size_t n, const char *what) {
    int T = 64; pthread_t th[64]; pop_t a[64]; size_t per = n / T / CHUNK * CHUNK;
    int64_t t = now_ns();
    for (int i = 0; i < T; i++) { a[i] = (pop_t){p + i * per, i == T - 1 ? n - i * per : per, cpu_of(i)}; pthread_create(&th[i], NULL, pop_thread, &a[i]); }
    for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
    logf_("populated %s %.0f GiB in %.0fs (%.2f GB/s)", what, n / (double)GiB, (now_ns() - t) / 1e9, n / ((now_ns() - t) / 1e9) / 1e9);
}

// ---------------------------------------------------------------- main
static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
#define ARG(name) (!strcmp(a, name) && v && ++i)
        if (ARG("--out")) P.out = v;
        else if (ARG("--arena-gib")) P.arena_gib = atof(v);
        else if (ARG("--probe-gib")) P.probe_gib = atof(v);
        else if (ARG("--log-gib")) P.log_gib = atof(v);
        else if (ARG("--stream-gib")) P.stream_gib = atof(v);
        else if (ARG("--pool-gib")) P.pool_gib = atof(v);
        else if (ARG("--cache-gib")) P.cache_gib = atof(v);
        else if (ARG("--reset-tries")) P.reset_tries = atoi(v);
        else if (!strcmp(a, "--no-reset-check")) P.no_reset_check = 1;  // smoke tests only
        else if (ARG("--min-drain")) P.min_drain = atof(v);
        else if (ARG("--threads")) P.threads = atoi(v);
        else if (ARG("--writers")) P.writers = atoi(v);
        else if (ARG("--max-service")) P.max_service = atoi(v);
        else if (ARG("--tpot")) P.tpot = atof(v);
        else if (ARG("--t-keep")) P.t_keep = atof(v);
        else if (ARG("--ddr-cap-gib")) P.ddr_cap_gib = atof(v);
        else if (ARG("--cmmh-node")) P.cmmh_node = atoi(v);
        else if (ARG("--cpu-node")) P.cpu_node = atoi(v);
        else if (ARG("--seed")) P.seed = atoi(v);
        else if (ARG("--sessions")) P.sessions_file = v;
        else if (ARG("--prefix")) P.prefix_file = v;
        else { fprintf(stderr, "unknown arg %s\n", a); return 1; }
    }
    if (numa_available() < 0) die("numa");
    cpu_of(0);
    int need_cpus = P.threads + P.writers + 2;  // + flusher + main
    logf_("CPUs on node %d: %d; benchmark threads %d (readers %d + writers %d + flusher + main)", P.cpu_node, n_cpus_local, need_cpus, P.threads, P.writers);
    if (need_cpus > n_cpus_local) { logf_("CPU oversubscription"); return 1; }
    load_trace();

    char path[600], cmd[700];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s/queue/done'", P.out); if (system(cmd)) die("mkdir");
#define OPEN(f, name, hdr) do { snprintf(path, sizeof path, "%s/" name, P.out); int fresh = access(path, F_OK); \
        f = fopen(path, "a"); if (!f) die(path); if (fresh) { fputs(hdr "\n", f); fflush(f); } } while (0)
    OPEN(f_res, "resumes.csv", "run_id,config,L,N,repeat,session,t_arrive,t_start,t_end,bytes,queue_ms,service_ms,write_GBps_during_service,unflushed_bytes");
    OPEN(f_runs, "runs.csv", "run_id,config,L,N,speed,duration_s,resumes,offered_read_gbs,read_gbs,write_gbs,device_written_gib,forced_flush_gib,unflushed_read_gib,ddr_peak_gib,live_kv_mean_gib,footprint_gib,live_kv_peak_gib,warmup_s,reset_s,warmup_capped,kv_per_session_gib,reset_probe_gbs,reset_probe_tries,settled_gbs,alloc_fail");
    OPEN(f_ts, "timeseries.csv", "run_id,t,read_bytes,write_bytes,flush_bytes,ddr_buffered,in_service,queued,write_q,live_kv_bytes");
    OPEN(f_probe, "probes.csv", "phase,t_s,gbs");

    arena_sz = (size_t)(P.arena_gib * GiB) / (2 * MiB) * (2 * MiB);
    probe_sz = (size_t)(P.probe_gib * GiB); log_sz = (size_t)(P.log_gib * GiB); stream_sz = (size_t)(P.stream_gib * GiB);
    pool_sz = (size_t)(P.pool_gib * GiB);
    if (P.no_reset_check) logf_("WARNING: --no-reset-check (smoke test only)");
    wsrc = alloc_node(WSRC, P.cpu_node); memset(wsrc, 0x5a, WSRC);
    probe_rgn = alloc_node(probe_sz, P.cmmh_node); arena = alloc_node(arena_sz, P.cmmh_node);
    stream_rgn = alloc_node(stream_sz, P.cmmh_node); log_rgn = alloc_node(log_sz, P.cmmh_node);
    // fill order: probe area first (oldest; each slot then stays unread until its single probe), arena, stream, log
    populate(probe_rgn, probe_sz, "probe area");
    if (pool_sz) { pool_rgn = alloc_node(pool_sz, P.cmmh_node); populate(pool_rgn, pool_sz, "drain probe pool"); }
    populate(arena, arena_sz, "KV arena");
    populate(stream_rgn, stream_sz, "stream region"); populate(log_rgn, log_sz, "log region");
    {
        void *pp[4] = {probe_rgn, arena, stream_rgn, log_rgn}; int st[4];
        move_pages(0, 4, pp, NULL, st, 0);
        logf_("page nodes: probe %d arena %d stream %d log %d", st[0], st[1], st[2], st[3]);
        for (int k = 0; k < 4; k++) if (st[k] != P.cmmh_node) { logf_("wrong node"); return 1; }
    }
    q_init(&rq); q_init(&wq);
    pthread_t th;
    for (int i = 0; i < P.threads; i++) pthread_create(&th, NULL, reader, (void *)(intptr_t)i);
    for (int i = 0; i < P.writers; i++) pthread_create(&th, NULL, writer, (void *)(intptr_t)i);
    pthread_create(&th, NULL, flusher, NULL);
    pin_cpu(cpu_of(P.threads + P.writers + 1));
    fill_end_ns = now_ns();
    write_meta(NULL);
    logf_("ready; waiting for commands in %s/queue/", P.out);

    char qdir[600]; snprintf(qdir, sizeof qdir, "%s/queue", P.out);
    for (;;) {
        DIR *d = opendir(qdir); char *names[256]; int nn = 0; struct dirent *e;
        while (d && (e = readdir(d)) && nn < 256) {
            size_t l = strlen(e->d_name);
            if (l > 4 && !strcmp(e->d_name + l - 4, ".cmd")) names[nn++] = strdup(e->d_name);
        }
        if (d) closedir(d);
        if (!nn) { sleep_ns(1000000000ll); continue; }
        qsort(names, nn, sizeof *names, cmp_str);
        char f[900], line[1024]; snprintf(f, sizeof f, "%s/%s", qdir, names[0]);
        FILE *fp = fopen(f, "r"); line[0] = 0; if (fp) { if (!fgets(line, sizeof line, fp)) line[0] = 0; fclose(fp); }
        char done[1000]; snprintf(done, sizeof done, "%s/done/%s", qdir, names[0]); rename(f, done);
        for (int i = 0; i < nn; i++) free(names[i]);
        char *kv[32]; int n = 0; for (char *t = strtok(line, " \t\n"); t && n < 32; t = strtok(NULL, " \t\n")) kv[n++] = t;
        if (!n) continue;
        logf_("command: %s", kv[0]);
        if (!strcmp(kv[0], "drain")) cmd_drain(kv + 1, n - 1);
        else if (!strcmp(kv[0], "writetest")) cmd_writetest(kv + 1, n - 1);
        else if (!strcmp(kv[0], "diag")) cmd_diag(kv + 1, n - 1);
        else if (!strcmp(kv[0], "run")) cmd_run(kv + 1, n - 1);
        else if (!strcmp(kv[0], "quit")) break;
        else logf_("unknown command %s", kv[0]);
    }
    logf_("quit (sink %lu)", (unsigned long)g_sink);
    return 0;
}
