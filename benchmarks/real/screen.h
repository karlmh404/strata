#ifndef STRATA_SCREEN_H
#define STRATA_SCREEN_H

// Benchmark-only selector. The parent translation unit supplies Strata,
// quantize(), power_bound() and the original FP32 exact_score().
#include <immintrin.h>

static int64_t dot_portable(const int8_t *w, const int16_t *q, int d) {
    int64_t sum = 0;
    for (int j = 0; j < d; ++j) sum += (int64_t)w[j] * q[j];
    return sum;
}

static inline __m256i products16(const int8_t *w, const int16_t *q) {
    __m128i bytes = _mm_loadu_si128((const __m128i_u *)w);
    __m256i x = _mm256_loadu_si256((const __m256i_u *)q);
    return _mm256_madd_epi16(_mm256_cvtepi8_epi16(bytes), x);
}

static inline int32_t reduce_small(__m256i sums) {
    __m128i v = _mm_add_epi32(_mm256_castsi256_si128(sums),
                             _mm256_extracti128_si256(sums, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_srli_si128(v, 4)));
}

static int64_t dot_avx2(const int8_t *w, const int16_t *q, int d) {
    if (d == 64) {
        __m256i lo = _mm256_add_epi32(products16(w, q),
                                     products16(w + 16, q + 16));
        __m256i hi = _mm256_add_epi32(products16(w + 32, q + 32),
                                     products16(w + 48, q + 48));
        return reduce_small(_mm256_add_epi32(lo, hi));
    }

    // At most 512 * 127 * 32767 per partial sum. Widen before combining.
    int64_t total = 0;
    int j = 0;
    while (j + 16 <= d) {
        int end = j + 512 < d ? j + 512 : d;
        __m256i sums = _mm256_setzero_si256();
        for (; j + 16 <= end; j += 16) {
            sums = _mm256_add_epi32(sums, products16(w + j, q + j));
        }
        total += reduce_small(sums);
    }
    for (; j < d; ++j) total += (int64_t)w[j] * q[j];
    return total;
}

typedef struct {
    size_t rows;
    size_t violations;
    size_t dot_errors;
} ScreenAudit;

static inline int screen_select(Strata *s, float *x, int avx,
                                int *evaluated, const float *reference,
                                ScreenAudit *audit) {
    const int d = s->dim;
    const double h = power_bound(x, d) / 32768.0;
    // In units of row_step * h. See screening.md for the derivation.
    int64_t margin = 128LL * d + 2LL * d * d;
    const double floor_error = 4.0 * d * FLT_MIN;
    for (int j = 0; j < d; ++j) {
        int q = quantize(x[j], h, 32767);
        s->query[j] = (int16_t)q;
        margin += abs(q);
    }

    int seed = 0;
    double peak = -INFINITY;
    for (int i = 0; i < s->vocab; ++i) {
        const int8_t *w = s->coarse + (size_t)i * d;
        int64_t a = avx ? dot_avx2(w, s->query, d)
                        : dot_portable(w, s->query, d);
        double unit = s->row_step[i] * h;
        double estimate = a * unit;
        s->upper[i] = (a + margin) * unit + floor_error;
        if (estimate > peak) {
            seed = i;
            peak = estimate;
        }
        if (audit) {
            double lower = (a - margin) * unit - floor_error;
            double y = reference[i];
            ++audit->rows;
            audit->violations += !(lower <= y && y <= s->upper[i]);
            audit->dot_errors += a != dot_portable(w, s->query, d);
        }
    }

    int best = seed;
    float score = exact_score(s, x, best);
    *evaluated = 1;
    for (int i = 0; i < s->vocab; ++i) {
        if (s->upper[i] < score || i == seed) continue;
        float candidate = exact_score(s, x, i);
        ++*evaluated;
        if (candidate > score || (candidate == score && i < best)) {
            best = i;
            score = candidate;
        }
    }
    return best;
}

#endif
