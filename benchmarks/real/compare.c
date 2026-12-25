// One common transformer body, six interchangeable greedy selectors.
#define STRATA_ENGINE_SOURCE "strata_hidden.c"
#define STRATA_EMBEDDED
#define TESTING
#include "projection.c"
#include "screen.h"

enum { STEPS = 128, ROUNDS = 9, REPLAYS = 7, TILE = 32 };
#include "tiled.h"
enum Method { DENSE, PACKED, GROUPED, PORTABLE, AVX, TILED, METHODS };
typedef struct { float *fp; int8_t *i8; } Layout;

static const char *names[] = {
    "Dense FP32", "Packed FP32", "Grouped", "Screen C", "Screen AVX2", "Tiled AVX2"
};
static char *prompts[] = {
    "Once upon a time", "There was a little girl", "One day",
    "A small dog", "The boy went outside", "It was raining"
};
enum { PROMPTS = sizeof(prompts) / sizeof(*prompts) };

static double seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

// Vectorize across rows, so each FP32 output still adds products in order.
static float *pack_fp32(const Strata *s) {
    float *out = malloc((size_t)s->vocab * s->dim * sizeof(*out));
    if (!out) abort();
    for (int i = 0; i + TILE <= s->vocab; i += TILE) {
        for (int j = 0; j < s->dim; ++j) {
            for (int k = 0; k < TILE; ++k) {
                out[(size_t)i * s->dim + TILE * j + k] =
                    s->weights[(size_t)(i + k) * s->dim + j];
            }
        }
    }
    return out;
}

static int packed_dense(Strata *s, const float *packed, float *x, float *out) {
    __m256 peaks[4];
    for (int k = 0; k < 4; ++k) peaks[k] = _mm256_set1_ps(-INFINITY);
    int i = 0;
    for (; i + TILE <= s->vocab; i += TILE) {
        const float *w = packed + (size_t)i * s->dim;
        __m256 acc[4] = {0};
        for (int j = 0; j < s->dim; ++j, w += TILE) {
            __m256 v = _mm256_set1_ps(x[j]);
            for (int k = 0; k < 4; ++k) {
                __m256 m = _mm256_mul_ps(v, _mm256_loadu_ps(w + 8 * k));
                acc[k] = _mm256_add_ps(acc[k], m);
            }
        }
        for (int k = 0; k < 4; ++k) {
            _mm256_storeu_ps(out + i + 8 * k, acc[k]);
            peaks[k] = _mm256_max_ps(peaks[k], acc[k]);
        }
    }
    if (i < s->vocab) {
        for (; i < s->vocab; ++i) out[i] = exact_score(s, x, i);
        return dense_winner(out, s->vocab);
    }
    __m256 high = _mm256_max_ps(_mm256_max_ps(peaks[0], peaks[1]),
                                _mm256_max_ps(peaks[2], peaks[3]));
    high = _mm256_max_ps(high, _mm256_permute2f128_ps(high, high, 1));
    high = _mm256_max_ps(high, _mm256_permute_ps(high, 0x4e));
    high = _mm256_max_ps(high, _mm256_permute_ps(high, 0xb1));
    for (int r = 0; r < s->vocab; r += 8) {
        __m256 hit = _mm256_cmp_ps(_mm256_loadu_ps(out + r), high, _CMP_EQ_OQ);
        unsigned mask = _mm256_movemask_ps(hit);
        if (mask) return r + __builtin_ctz(mask);
    }
    abort();
}

static Layout pack_all(const Strata *s) {
    return (Layout){pack_fp32(s), pack_i8(s)};
}

static int pick(enum Method method, Strata *s, Layout packed, float *x,
                float *out, int *evaluated) {
    *evaluated = s->vocab;
    switch (method) {
        case DENSE:
            matmul(out, x, s->weights, s->dim, s->vocab);
            return dense_winner(out, s->vocab);
        case PACKED:
            return packed_dense(s, packed.fp, x, out);
        case GROUPED:
            return strata_select(s, x, NULL, evaluated);
        case PORTABLE:
            return screen_select(s, x, 0, evaluated, NULL, NULL);
        case AVX:
            return screen_select(s, x, 1, evaluated, NULL, NULL);
        case TILED:
            return tiled_select(s, packed.i8, x, evaluated, NULL, NULL);
        default: abort();
    }
}

static void verify(Strata *s, Layout packed, float *x, float *out,
                   float *ref, ScreenAudit *audit) {
    int n;
    int token = pick(DENSE, s, packed, x, ref, &n);
    int fast = screen_select(s, x, 1, &n, ref, audit);
    if (fast != token || n < 1 || n > s->vocab ||
        tiled_select(s, packed.i8, x, &n, ref, audit) != token ||
        pick(PORTABLE, s, packed, x, out, &n) != token ||
        pick(PACKED, s, packed, x, out, &n) != token ||
        memcmp(ref, out, sizeof(float) * s->vocab) ||
        strata_select(s, x, ref, &n) != token ||
        audit->violations || audit->dot_errors || bound_violations) {
        fprintf(stderr, "Validation failure at d=%d, row checks=%zu, bounds=%zu, dots=%zu\n",
                s->dim, audit->rows, audit->violations + bound_violations,
                audit->dot_errors);
        exit(1);
    }
}

static void edge_tests(void) {
    static const int dims[] = {1, 8, 14, 15, 16, 17, 18, 30, 63, 64, 65, 127,
                               128, 384, 510, 511, 512, 513, 514, 768, 896, 1024, 1026, 1536, 2046, 2047, 2048};
    enum { V = 64 };
    float *w = malloc(V * 2048 * sizeof(float));
    if (!w) abort();
    float x[2048], out[V], ref[V];
    ScreenAudit audit = {0};
    int cases = 0;
    for (size_t k = 0; k < sizeof(dims) / sizeof(*dims); ++k) {
        int d = dims[k];
        for (int mode = 0; mode < 12; ++mode) {
            for (int j = 0; j < d; ++j) {
                x[j] = mode == 0 ? 0 : mode == 1 ? FLT_TRUE_MIN :
                       mode == 2 ? 1048576 : mode == 3 ? -0.99999994f :
                       mode == 4 ? (j % 2 ? 1 : -1) : 0.99999994f;
                for (int i = 0; i < V; ++i) {
                    int z = (j * 17 + 13 * i) % 253 - 126;
                    w[i * d + j] = mode == 1 ? FLT_TRUE_MIN * z :
                        mode == 2 ? z * 8192.0f :
                        mode == 3 || mode == 5 ? (i & 1 ? -1 : 1) * 0.99999994f :
                        mode == 6 ? 0.5f : mode == 7 ? 0.0f : z / 127.0f;
                }
            }
            if (mode == 6) w[d] = nextafterf(0.5f, 1.0f);
            if (mode == 7) {
                w[0] = 0.5f;
                if (d > 1) { w[d] = 0.25390625f; w[d + 1] = 0.24609375f; }
            }
            if (mode >= 8) {
                uint32_t state = 0x31415926u + 19u * d + mode;
                for (int j = 0; j < d; ++j) {
                    state = 1664525u * state + 1013904223u;
                    x[j] = ldexpf((float)(int)(state >> 8) - 8388608.0f,
                                  mode == 8 ? -97 : mode == 9 ? -169 : -21);
                    for (int i = 0; i < V; ++i) {
                        state = 1664525u * state + 1013904223u;
                        w[i * d + j] = ldexpf((float)(int)(state >> 8) - 8388608.0f,
                                               mode == 8 ? -96 : -24 - i % 23);
                    }
                }
            }
            Strata s = strata_create(w, mode == 11 ? V - 1 : V, d);
            Layout packed = pack_all(&s);
            verify(&s, packed, x, out, ref, &audit);
            free(packed.fp);
            free(packed.i8);
            strata_free(&s);
            ++cases;
        }
    }
    free(w);
    printf("Screen tests: %d cases, %zu interval checks, zero violations\n", cases, audit.rows);
}

// The long tiled path must exceed INT32_MAX on a single row without
// overflowing. Check both signs and the non-multiple-of-512 tail.
static void wide_dot_tests(void) {
    const int widths[] = {514, 518, 768, 896, 1024, 1026, 1536, 2048};
    size_t rows = 0;
    for (size_t k = 0; k < sizeof(widths) / sizeof(*widths); ++k) {
        int d = widths[k], vocab = 32;
        float *w = malloc((size_t)vocab * d * sizeof(*w));
        float *x = malloc((size_t)d * sizeof(*x));
        if (!w || !x) abort();
        for (int j = 0; j < d; ++j) {
            x[j] = j % 2 ? -0.99999994f : 0.99999994f;
            for (int i = 0; i < vocab; ++i)
                w[(size_t)i * d + j] = i % 2 ? -x[j] : x[j];
        }
        Strata s = strata_create(w, vocab, d);
        int8_t *packed = pack_i8(&s);
        if (!packed) abort();
        float ref[32];
        int n = 0;
        ScreenAudit audit = {0};
        matmul(ref, x, w, d, vocab);
        int token = tiled_select(&s, packed, x, &n, ref, &audit);
        if (token != 0 || audit.violations || audit.dot_errors ||
            audit.rows != (size_t)vocab ||
            dot_portable(s.coarse, s.query, d) != (int64_t)d * 127 * 32767 ||
            dot_portable(s.coarse + d, s.query, d) != -(int64_t)d * 127 * 32767)
            abort();
        rows += audit.rows;
        free(packed);
        strata_free(&s);
        free(x);
        free(w);
    }
    printf("Wide tiled overflow tests: %zu row checks, zero violations\n", rows);
}

typedef struct {
    int ids[256], length;
    int next[STEPS], steps;
} Prompt;

typedef struct {
    double projection[METHODS], decode[METHODS];
} Timings;

// In the two-method experiment, compare both kernels directly to the
// upstream classifier and check every tiled interval and integer dot.
static int check_pair(Strata *s, Layout packed, float *x, float *out,
                      float *ref, ScreenAudit *audit) {
    int n = 0;
    int token = pick(DENSE, s, packed, x, ref, &n);
    int baseline = packed_dense(s, packed.fp, x, out);
    int actual = tiled_select(s, packed.i8, x, &n, ref, audit);
    if (baseline != token || actual != token || n < 1 || n > s->vocab ||
        memcmp(out, ref, (size_t)s->vocab * sizeof(float)) ||
        audit->violations || audit->dot_errors) {
        fprintf(stderr, "Pair audit failed: expected=%d packed=%d tiled=%d "
                "bounds=%zu dots=%zu\n", token, baseline, actual,
                audit->violations, audit->dot_errors);
        exit(1);
    }
    return n;
}

enum { PAIR_ROUNDS = 8, PAIR_STEPS = 32 };

static int compare_counts(const void *pa, const void *pb) {
    int a = *(const int *)pa, b = *(const int *)pb;
    return (a > b) - (a < b);
}

static int capture(Transformer *model, Tokenizer *tok, Strata *s, Layout packed,
                   Prompt *items, float *features, int *expected, int *generated,
                   int pair) {
    float *ref = malloc(sizeof(float) * s->vocab);
    if (!ref) abort();
    ScreenAudit audit = {0};
    int count = 0;
    int candidates[PROMPTS * STEPS];
    long decode_rows = 0;
    int decode_max = 0;
    int limit = pair ? PAIR_STEPS : STEPS;
    for (int p = 0; p < PROMPTS; ++p) {
        Prompt *a = items + p;
        encode(tok, prompts[p], 1, 0, a->ids, &a->length);
        if (a->length < 1 || a->length > limit) abort();
        int token = a->ids[0];
        for (int pos = 0; pos < limit; ++pos) {
            forward(model, token, pos);
            float *x = features + (size_t)count * s->dim;
            memcpy(x, model->state.x, sizeof(float) * s->dim);
            if (pair) {
                candidates[count] = check_pair(s, packed, x, model->state.logits,
                                               ref, &audit);
                // Match the timed window in decode_batch, including its first
                // prediction from the final prompt token.
                int decoding = pos + 1 >= a->length;
                int rows = candidates[count];
                if (decoding) {
                    decode_rows += rows;
                    if (rows > decode_max) decode_max = rows;
                }
                if (10L * rows >= s->vocab) {
                    printf("Heavy refinement: prompt=%d pos=%d phase=%s rows=%d\n",
                           p + 1, pos, decoding ? "decode" : "prefill", rows);
                }
            } else {
                verify(s, packed, x, model->state.logits, ref, &audit);
            }
            int next = dense_winner(ref, s->vocab);
            expected[count++] = a->next[pos] = next;
            ++a->steps;
            if (pos + 1 >= a->length) ++*generated;
            token = pos + 1 < a->length ? a->ids[pos + 1] : next;
            if (token == 2) break;
        }
    }
    free(ref);
    if (audit.rows != (size_t)count * s->vocab * (pair ? 1 : 2)) abort();
    printf("Model audit: %d decisions, %zu interval checks, %zu bound violations, "
           "%zu dot errors\n", count, audit.rows, audit.violations, audit.dot_errors);
    if (pair && count) {
        qsort(candidates, count, sizeof(int), compare_counts);
        printf("Tiled exact rows per decision: median=%d p95=%d max=%d\n",
               candidates[(count - 1) / 2], candidates[(95 * count - 1) / 100],
               candidates[count - 1]);
        if (*generated) {
            printf("Decode-only exact rows: decisions=%d mean=%.3f max=%d\n",
                   *generated, (double)decode_rows / *generated, decode_max);
        }
    }
    return count;
}

static double replay(enum Method m, Strata *s, Layout packed, float *features,
                     int count, int *expected, float *out, long *evals, int repeats) {
    *evals = 0;
    double start = seconds();
    for (int rep = 0; rep < repeats; ++rep) {
        for (int i = 0; i < count; ++i) {
            int n;
            int next = pick(m, s, packed, features + (size_t)i * s->dim, out, &n);
            if (next != expected[i]) {
                fprintf(stderr, "%s: wrong token at replay index %d\n", names[m], i);
                exit(1);
            }
            *evals += n;
        }
    }
    return (seconds() - start) / repeats;
}

static double decode_batch(enum Method m, Transformer *model, Strata *s,
                           Layout packed, const Prompt *items) {
    double elapsed = 0;
    for (int p = 0; p < PROMPTS; ++p) {
        const Prompt *a = items + p;
        for (int pos = 0; pos < a->length - 1; ++pos) {
            forward(model, a->ids[pos], pos);
        }
        int token = a->ids[a->length - 1];
        double start = seconds();
        for (int pos = a->length - 1; pos < a->steps; ++pos) {
            forward(model, token, pos);
            int n;
            token = pick(m, s, packed, model->state.x, model->state.logits, &n);
            if (token != a->next[pos]) {
                fprintf(stderr, "%s: prompt %d, position %d: got %d, expected %d\n",
                        names[m], p, pos, token, a->next[pos]);
                exit(1);
            }
        }
        elapsed += seconds() - start;
    }
    return elapsed;
}

static int order(const void *pa, const void *pb) {
    double a = *(const double *)pa, b = *(const double *)pb;
    return (a > b) - (a < b);
}

static double median(double *data) {
    qsort(data, ROUNDS, sizeof(*data), order);
    return data[ROUNDS / 2];
}

static void report(Timings *times, long *evals, int count, int generated) {
    printf("Median of %d rounds, %d distinct prompts, %d generated tokens/round\n",
           ROUNDS, PROMPTS, generated);
    puts("Method        us/projection   tokens/s   FP32 rows/decision");
    for (int m = 0; m < METHODS; ++m) {
        double proj[ROUNDS], dec[ROUNDS];
        for (int r = 0; r < ROUNDS; ++r) {
            proj[r] = times[r].projection[m];
            dec[r] = times[r].decode[m];
        }
        printf("%-13s %12.3f %10.1f %17.3f\n", names[m],
               median(proj) * 1e6 / count, generated / median(dec),
               (double)evals[m] / (REPLAYS * count));
    }
    puts("Tiled AVX2 paired speedups (median). Above 1x favors Strata.");
    for (int m = 0; m < TILED; ++m) {
        double proj[ROUNDS], dec[ROUNDS];
        int wins = 0;
        for (int r = 0; r < ROUNDS; ++r) {
            proj[r] = times[r].projection[m] / times[r].projection[TILED];
            dec[r] = times[r].decode[m] / times[r].decode[TILED];
            wins += dec[r] > 1;
        }
        double p50 = median(dec);
        printf("vs %-12s  projection %6.3fx  decode %6.3fx  IQR [%.3f, %.3f]  wins %d/%d\n",
               names[m], median(proj), p50, dec[ROUNDS / 4], dec[3 * ROUNDS / 4],
               wins, ROUNDS);
    }
}

// The eight-round comparison balances first and second place. Report
// the ratios within rounds as well as the raw wall time of each method.
static double pair_median(double *v) {
    qsort(v, PAIR_ROUNDS, sizeof(*v), order);
    return 0.5 * (v[PAIR_ROUNDS / 2 - 1] + v[PAIR_ROUNDS / 2]);
}

static void pair_bench(Transformer *model, Strata *s, Layout packed, Prompt *items,
                       float *features, int *expected, int count, int generated) {
    const enum Method methods[2] = {PACKED, TILED};
    double proj[2][PAIR_ROUNDS], speed[2][PAIR_ROUNDS];
    double proj_ratio[PAIR_ROUNDS], decode_ratio[PAIR_ROUNDS];
    int pw = 0, dw = 0;
    long evals[2];
    printf("Paired run: %d prompts, %d generated tokens per round, one warmup\n",
           PROMPTS, generated);
    puts("Round    packed_us    tiled_us    packed_tok/s    tiled_tok/s");
    for (int r = -1; r < PAIR_ROUNDS; ++r) {
        // Keep the projection replays outside the timed decode pair.
        for (int k = 0; k < 2; ++k) {
            int m = k ^ (r & 1);
            double t = replay(methods[m], s, packed, features, count, expected,
                              model->state.logits, &evals[m], 2);
            if (r >= 0) proj[m][r] = 1e6 * t / count;
        }
        for (int k = 0; k < 2; ++k) {
            int m = k ^ (r & 1);
            double t = decode_batch(methods[m], model, s, packed, items);
            if (r >= 0) speed[m][r] = generated / t;
        }
        if (r < 0) continue;
        proj_ratio[r] = proj[0][r] / proj[1][r];
        decode_ratio[r] = speed[1][r] / speed[0][r];
        pw += proj_ratio[r] > 1;
        dw += decode_ratio[r] > 1;
        printf("%5d %12.2f %11.2f %15.2f %14.2f\n", r + 1, proj[0][r],
               proj[1][r], speed[0][r], speed[1][r]);
    }
    puts("Independent generation: zero token mismatches");
    printf("Tiled mean exact rows: %.3f of %d\n", (double)evals[1] / (2 * count), s->vocab);
    for (int i = 0; i < 2; ++i) {
        printf("%-12s median projection %.2f us, median decode %.2f tokens/s\n",
               names[methods[i]], pair_median(proj[i]), pair_median(speed[i]));
    }
    printf("Tiled vs packed: projection %.3fx (%d/%d wins), decode %.3fx (%d/%d wins)\n",
           pair_median(proj_ratio), pw, PAIR_ROUNDS, pair_median(decode_ratio),
           dw, PAIR_ROUNDS);
}

#ifndef STRATA_COMPARE_MAIN
#define STRATA_COMPARE_MAIN main
#endif
int STRATA_COMPARE_MAIN(int argc, char **argv) {
    if (argc != 3 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 ||
        DBL_MANT_DIG != 53 || FLT_EVAL_METHOD != 0 ||
        fegetround() != FE_TONEAREST || (_mm_getcsr() & 0x8040)) {
        fputs("Expected model and tokenizer, IEEE arithmetic, FTZ/DAZ off\n", stderr);
        return 2;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (self_test()) return 1;
    edge_tests();
    wide_dot_tests();
    Transformer model;
    Tokenizer tok;
    build_transformer(&model, argv[1]);
    if (model.config.seq_len < STEPS) return 2;
    build_tokenizer(&tok, argv[2], model.config.vocab_size);
    Strata s = strata_create(model.weights.wcls, model.config.vocab_size, model.config.dim);
    printf("Shape: %d x %d\n", s.vocab, s.dim);
    Layout packed = pack_all(&s);
    if (!packed.i8) puts("Tiled AVX2 falls back to Screen AVX2 for this shape.");
    float *features = malloc(sizeof(float) * PROMPTS * STEPS * s.dim);
    if (!features) abort();
    Prompt items[PROMPTS] = {0};
    int expected[PROMPTS * STEPS], generated = 0;
    int pair = getenv("STRATA_PAIR_ONLY") != NULL;
    if (pair && !packed.i8) {
        fputs("Paired run needs the tiled kernel for this shape.\n", stderr);
        return 2;
    }
    int count = capture(&model, &tok, &s, packed, items, features, expected,
                        &generated, pair);
    if (!count || !generated) return 1;

    if (pair || getenv("STRATA_AUDIT_ONLY")) {
        if (pair && !getenv("STRATA_AUDIT_ONLY")) {
            pair_bench(&model, &s, packed, items, features, expected, count, generated);
        }
        free(features);
        free(packed.fp);
        free(packed.i8);
        strata_free(&s);
        free_tokenizer(&tok);
        free_transformer(&model);
        return 0;
    }
    Timings times[ROUNDS];
    long evals[METHODS];
    for (int r = -1; r < ROUNDS; ++r) {
        for (int k = 0; k < METHODS; ++k) {
            int m = (r + METHODS + ((r & 1) ? METHODS - 1 - k : k)) % METHODS;
            double proj = replay(m, &s, packed, features, count, expected,
                                 model.state.logits, &evals[m], REPLAYS);
            double dec = decode_batch(m, &model, &s, packed, items);
            if (r >= 0) {
                times[r].projection[m] = proj;
                times[r].decode[m] = dec;
            }
        }
        if (r >= 0) printf("Round %d/%d complete\n", r + 1, ROUNDS);
    }
    puts("Independent generation: zero token mismatches");
    report(times, evals, count, generated);
    free(features);
    free(packed.fp);
    free(packed.i8);
    strata_free(&s);
    free_tokenizer(&tok);
    free_transformer(&model);
    return 0;
}
