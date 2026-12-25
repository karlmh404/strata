// Projection-only experiment with a blockwise signed INT8 control.
// Reuse the reference capture, timing utilities and audited exact selectors.
#define STRATA_COMPARE_MAIN strata_compare_main
#include "compare.c"
#undef STRATA_COMPARE_MAIN

enum { BLOCK8 = 32, QUANT_METHODS = 3, QUANT_ROUNDS = 6 };

typedef struct {
    float scale;
    int8_t values[BLOCK8];
} Block8;

// Symmetric max-abs scaling, with FP32 scales (not the GGML Q8_0 format).
static void quantize_block(const float *x, Block8 *b) {
    float high = 0;
    for (int j = 0; j < BLOCK8; ++j) high = fmaxf(high, fabsf(x[j]));
    b->scale = high / 127.0f;
    if (b->scale == 0) {
        memset(b->values, 0, sizeof(b->values));
        return;
    }
    for (int j = 0; j < BLOCK8; ++j) {
        float v = roundf(x[j] / b->scale);
        b->values[j] = (int8_t)fmaxf(-127, fminf(127, v));
    }
}

// maddubs uses unsigned x signed bytes. Move the weight sign onto the
// activation. Neither operand contains -128, so pair sums cannot saturate.
static inline __m256i block_products(const Block8 *w, const Block8 *x) {
    __m256i a = _mm256_loadu_si256((const __m256i_u *)w->values);
    __m256i b = _mm256_loadu_si256((const __m256i_u *)x->values);
    __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(a),
                                        _mm256_sign_epi8(b, a));
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

static void test_block_products(void) {
    uint32_t state = 123456789;
    Block8 w, x;
    for (int i = 0; i < 2048; ++i) {
        int32_t expected = 0;
        for (int j = 0; j < BLOCK8; ++j) {
            state = 1664525u * state + 1013904223u;
            w.values[j] = i < 4 ? (i & 1 ? -127 : 127) : (int)(state % 255) - 127;
            state = 1664525u * state + 1013904223u;
            x.values[j] = i < 4 ? (i & 2 ? -127 : 127) : (int)(state % 255) - 127;
            expected += (int)w.values[j] * x.values[j];
        }
        if (reduce_small(block_products(&w, &x)) != expected) abort();
    }
    puts("Block INT8 integer dot tests: 2048 passed");
}

static Block8 *block_pack(const Strata *s) {
    if (s->dim % BLOCK8) abort();
    size_t n = (size_t)s->vocab * s->dim / BLOCK8;
    Block8 *blocks = malloc(n * sizeof(*blocks));
    if (!blocks) abort();
    for (size_t i = 0; i < n; ++i)
        quantize_block(s->weights + i * BLOCK8, blocks + i);
    return blocks;
}

static int block_select(Strata *s, const Block8 *w, const float *x, float *out) {
    int groups = s->dim / BLOCK8;
    Block8 query[groups];
    for (int j = 0; j < groups; ++j)
        quantize_block(x + j * BLOCK8, query + j);
    int best = 0;
    float high = -INFINITY;
    for (int i = 0; i < s->vocab; ++i) {
        __m256 sum = _mm256_setzero_ps();
        for (int j = 0; j < groups; ++j, ++w) {
            __m256 p = _mm256_cvtepi32_ps(block_products(w, query + j));
            __m256 scale = _mm256_set1_ps(w->scale * query[j].scale);
            sum = _mm256_add_ps(sum, _mm256_mul_ps(p, scale));
        }
        __m128 a = _mm_add_ps(_mm256_castps256_ps128(sum),
                              _mm256_extractf128_ps(sum, 1));
        a = _mm_add_ps(a, _mm_movehl_ps(a, a));
        a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
        float score = _mm_cvtss_f32(a);
        out[i] = score;
        if (score > high) {
            high = score;
            best = i;
        }
    }
    return best;
}

static int select_quant(int m, Strata *s, Layout packed, const Block8 *blocks,
                        float *x, float *out) {
    int n;
    if (m == 0) return pick(PACKED, s, packed, x, out, &n);
    if (m == 1) return block_select(s, blocks, x, out);
    if (m == 2) return pick(TILED, s, packed, x, out, &n);
    abort();
}

// On the dense trajectory, compare token agreement and exact score lost
// by the approximate classifier. A mismatch is a result, not a test failure.
static void quant_audit(Strata *s, Layout packed, Block8 *blocks,
                        float *features, int *expected, int count) {
    float *out = malloc(sizeof(float) * s->vocab);
    if (!out) abort();
    int mismatch = 0;
    double max_regret = 0, sum_regret = 0;
    for (int k = 0; k < count; ++k) {
        float *x = features + (size_t)k * s->dim;
        int token = block_select(s, blocks, x, out);
        if (!isfinite(out[token]) || token != dense_winner(out, s->vocab)) abort();
        if (token != expected[k]) {
            ++mismatch;
            double regret = (double)exact_score(s, x, expected[k]) - exact_score(s, x, token);
            if (regret < 0) abort();
            sum_regret += regret;
            max_regret = fmax(max_regret, regret);
        }
        if (select_quant(2, s, packed, blocks, x, out) != expected[k]) abort();
    }
    printf("Block INT8 greedy mismatches: %d / %d (%.2f%%)\n",
           mismatch, count, 100.0 * mismatch / count);
    printf("Block INT8 exact score loss: mean %.9g max %.9g\n", sum_regret / count, max_regret);
    printf("Strata greedy mismatches: 0 / %d\n", count);
    free(out);
}

static double quant_replay(int m, Strata *s, Layout packed, Block8 *blocks,
                           float *features, int *expected, int count, float *out) {
    unsigned checksum = 0;
    double start = seconds();
    for (int k = 0; k < count; ++k) {
        int token = select_quant(m, s, packed, blocks,
                                 features + (size_t)k * s->dim, out);
        if (m != 1 && token != expected[k]) abort();
        checksum += (unsigned)token;
    }
    double elapsed = seconds() - start;
    // Keep an observable token checksum outside the timed interval.
    static volatile unsigned sink;
    sink = checksum;
    return elapsed * 1e6 / count;
}

static double quant_median(double *x) {
    qsort(x, QUANT_ROUNDS, sizeof(*x), order);
    return 0.5 * (x[QUANT_ROUNDS / 2 - 1] + x[QUANT_ROUNDS / 2]);
}

int main(int argc, char **argv) {
    if (argc != 3 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 ||
        DBL_MANT_DIG != 53 || FLT_EVAL_METHOD != 0 ||
        fegetround() != FE_TONEAREST || (_mm_getcsr() & 0x8040)) {
        fputs("Expected model and tokenizer, IEEE arithmetic\n", stderr);
        return 2;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (self_test()) return 1;
    edge_tests();
    wide_dot_tests();
    test_block_products();
    Transformer model;
    Tokenizer tok;
    build_transformer(&model, argv[1]);
    if (model.config.seq_len < STEPS) return 2;
    build_tokenizer(&tok, argv[2], model.config.vocab_size);
    Strata s = strata_create(model.weights.wcls, model.config.vocab_size, model.config.dim);
    if (s.dim % BLOCK8) return 2;
    Layout packed = pack_all(&s);
    if (!packed.i8) return 2;
    Block8 *blocks = block_pack(&s);
    float *features = malloc(sizeof(float) * PROMPTS * STEPS * s.dim);
    if (!features) abort();
    Prompt items[PROMPTS] = {0};
    int expected[PROMPTS * STEPS], generated = 0;
    printf("Shape: %d x %d\n", s.vocab, s.dim);
    int count = capture(&model, &tok, &s, packed, items, features,
                        expected, &generated, 1);
    if (!count) abort();
    quant_audit(&s, packed, blocks, features, expected, count);
    size_t entries = (size_t)s.vocab * s.dim;
    printf("Weight payload: FP32=%zu bytes, block INT8=%zu bytes, "
           "tiled INT8 + original FP32=%zu bytes (excluding metadata)\n",
           entries * sizeof(float), entries / BLOCK8 * sizeof(Block8),
           entries * (sizeof(float) + sizeof(int8_t)));

    if (!getenv("STRATA_AUDIT_ONLY")) {
        double times[QUANT_METHODS][QUANT_ROUNDS], ratios[2][QUANT_ROUNDS];
        // Six permutations balance execution order. Each method uses the
        // identical saved activations and performs query packing + argmax.
        const int permutations[6][3] = {
            {0,1,2}, {0,2,1}, {1,0,2}, {1,2,0}, {2,0,1}, {2,1,0}
        };
        puts("Round    packed_us    block8_us    strata_us");
        for (int r = -1; r < QUANT_ROUNDS; ++r) {
            for (int k = 0; k < QUANT_METHODS; ++k) {
                int m = permutations[r < 0 ? 0 : r][k];
                double t = quant_replay(m, &s, packed, blocks, features,
                                        expected, count, model.state.logits);
                if (r >= 0) times[m][r] = t;
            }
            if (r < 0) continue;
            printf("%5d %12.2f %12.2f %12.2f\n", r+1, times[0][r], times[1][r], times[2][r]);
            ratios[0][r] = times[0][r] / times[2][r];
            ratios[1][r] = times[1][r] / times[2][r];
        }
        printf("Median us/projection: packed %.2f, block INT8 %.2f, Strata %.2f\n",
               quant_median(times[0]), quant_median(times[1]), quant_median(times[2]));
        printf("Strata paired speedup vs packed %.3fx; vs block INT8 %.3fx\n",
               quant_median(ratios[0]), quant_median(ratios[1]));
    }
    free(features);
    free(blocks);
    free(packed.fp);
    free(packed.i8);
    strata_free(&s);
    free_tokenizer(&tok);
    free_transformer(&model);
    return 0;
}
