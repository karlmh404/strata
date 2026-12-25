#ifndef STRATA_TILED_H
#define STRATA_TILED_H

// A tile holds 32 rows. For each column pair, keep the 2 bytes for
// each row together so that madd computes 8 independent partial sums.
static int8_t *pack_i8(const Strata *s) {
    if (s->dim % 2 || s->dim > 2048 || s->vocab % TILE) return NULL;
    int8_t *packed = malloc((size_t)s->vocab * s->dim);
    if (!packed) abort();
    for (int i = 0; i < s->vocab; i += TILE) {
        for (int j = 0; j < s->dim; j += 2) {
            for (int k = 0; k < TILE; ++k) {
                memcpy(packed + (size_t)i * s->dim + TILE * j + 2 * k,
                       s->coarse + (size_t)(i + k) * s->dim + j, 2);
            }
        }
    }
    return packed;
}

// Use unsigned magnitude bits so a NaN or infinity reaches power_bound()
// and triggers the same input-range check as the portable implementation.
static double activation_step(const float *x, int d) {
    if (d % 8) return power_bound(x, d) / 32768.0;
    __m256i peak = _mm256_setzero_si256();
    for (int j = 0; j < d; j += 8) {
        __m256i v = _mm256_castps_si256(_mm256_loadu_ps(x + j));
        v = _mm256_and_si256(v, _mm256_set1_epi32(INT32_MAX));
        peak = _mm256_max_epu32(peak, v);
    }
    __m128i m = _mm_max_epu32(_mm256_extracti128_si256(peak, 1),
                              _mm256_castsi256_si128(peak));
    m = _mm_max_epu32(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu32(m, _mm_srli_si128(m, 4));
    float high = _mm_cvtss_f32(_mm_castsi128_ps(m));
    return power_bound(&high, 1) / 32768.0;
}

static inline __m128i round_four(__m128 v, __m256d inv) {
    __m256d scaled = _mm256_mul_pd(_mm256_cvtps_pd(v), inv);
    __m256d rounded = _mm256_add_pd(scaled, _mm256_set1_pd(0.5));
    return _mm256_cvttpd_epi32(rounded);
}

// The inputs are binary32. After power-of-two rescaling, no non-tie
// just below a half-integer is close enough to round up in binary64.
static int query_l1(const float *x, int16_t *q, int d, double h) {
    __m256d inv = _mm256_set1_pd(1.0 / h);
    __m256i sum = _mm256_setzero_si256();
    int j = 0;
    for (; j + 8 <= d; j += 8) {
        __m256 v = _mm256_loadu_ps(x + j);
        __m256 mag = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v);
        __m128i lo = round_four(_mm256_castps256_ps128(mag), inv);
        __m128i hi = round_four(_mm256_extractf128_ps(mag, 1), inv);
        __m256i a = _mm256_set_m128i(hi, lo);
        a = _mm256_min_epi32(a, _mm256_set1_epi32(32767));
        sum = _mm256_add_epi32(sum, a);
        a = _mm256_sign_epi32(a, _mm256_castps_si256(v));
        __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(a),
                                        _mm256_extracti128_si256(a, 1));
        _mm_storeu_si128((__m128i_u *)(q + j), words);
    }
    int total = reduce_small(sum);
    for (; j < d; ++j) {
        q[j] = quantize(x[j], h, 32767);
        total += abs(q[j]);
    }
    return total;
}

static int tiled_select(Strata *s, const int8_t *packed, float *x,
                        int *evaluated, const float *ref, ScreenAudit *audit) {
    if (!packed) return screen_select(s, x, 1, evaluated, ref, audit);
    int d = s->dim;
    double h = activation_step(x, d);
    int64_t l1 = query_l1(x, s->query, d, h);
    // Bound the FP32 rounding error using sum |x| <= h * (l1 + d).
    // Divide by a*h and round upward to whole integer-dot units.
    int64_t rounding = (d * (l1 + d) + 16383) / 16384;
    int64_t margin = 128LL * d + l1 + rounding;
    if (audit) {
        if (h != power_bound(x, d) / 32768.0) abort();
        for (int j = 0; j < d; ++j) {
            if (s->query[j] != quantize(x[j], h, 32767)) abort();
        }
    }

    __m256d peak = _mm256_set1_pd(-INFINITY);
    const __m256d delta = _mm256_set1_pd((double)margin);
    const __m256d scale = _mm256_set1_pd(h);
    const __m256d tiny = _mm256_set1_pd(4.0 * d * FLT_MIN);
    for (int i = 0; i < s->vocab; i += TILE) {
        // Each block has at most 512 products per row, so signed int32
        // cannot overflow. Binary64 exactly represents the widened sums
        // and their total over the supported 2048 coordinates.
        __m256d totals[8] = {0};
        for (int lo = 0; lo < d; lo += 512) {
            int hi = lo + 512 < d ? lo + 512 : d;
            __m256i sums[4] = {0};
            for (int j = lo; j < hi; j += 2, packed += 2 * TILE) {
                int32_t pair;
                memcpy(&pair, s->query + j, sizeof(pair));
                __m256i q = _mm256_set1_epi32(pair);
                for (int k = 0; k < 4; ++k) {
                    __m128i w = _mm_loadu_si128((const __m128i_u *)(packed + 16 * k));
                    __m256i p = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w), q);
                    sums[k] = _mm256_add_epi32(sums[k], p);
                }
            }
            for (int k = 0; k < 4; ++k) {
                __m256d low = _mm256_cvtepi32_pd(_mm256_castsi256_si128(sums[k]));
                __m256d high = _mm256_cvtepi32_pd(_mm256_extracti128_si256(sums[k], 1));
                if (lo == 0) {
                    totals[2*k] = low;
                    totals[2*k + 1] = high;
                } else {
                    totals[2*k] = _mm256_add_pd(totals[2*k], low);
                    totals[2*k + 1] = _mm256_add_pd(totals[2*k + 1], high);
                }
            }
        }
        for (int k = 0; k < 4; ++k) {
            for (int b = 0; b < 2; ++b) {
                int row = i + k * 8 + b * 4;
                __m256d scores = totals[2*k + b];
                __m256d unit = _mm256_mul_pd(scale, _mm256_loadu_pd(s->row_step + row));
                __m256d lower = _mm256_sub_pd(
                    _mm256_mul_pd(_mm256_sub_pd(scores, delta), unit), tiny);
                __m256d upper = _mm256_add_pd(
                    _mm256_mul_pd(_mm256_add_pd(scores, delta), unit), tiny);
                peak = _mm256_max_pd(peak, lower);
                _mm256_storeu_pd(s->upper + row, upper);
                if (audit) {
                    double lows[4], dots[4];
                    _mm256_storeu_pd(lows, lower);
                    _mm256_storeu_pd(dots, scores);
                    for (int t = 0; t < 4; ++t) {
                        int r = row + t;
                        const int8_t *w = s->coarse + (size_t)r * d;
                        ++audit->rows;
                        audit->dot_errors += dots[t] != dot_portable(w, s->query, d);
                        audit->violations += !(lows[t] <= ref[r] && ref[r] <= s->upper[r]);
                    }
                }
            }
        }
    }

    peak = _mm256_max_pd(peak, _mm256_permute2f128_pd(peak, peak, 1));
    peak = _mm256_max_pd(peak, _mm256_permute_pd(peak, 5));
    int best = -1;
    float score = -INFINITY;
    *evaluated = 0;
    for (int i = 0; i < s->vocab; i += 4) {
        __m256d upper = _mm256_loadu_pd(s->upper + i);
        unsigned mask = _mm256_movemask_pd(_mm256_cmp_pd(upper, peak, _CMP_GE_OQ));
        while (mask) {
            int r = i + __builtin_ctz(mask);
            mask &= mask - 1;
            float y = exact_score(s, x, r);
            ++*evaluated;
            if (y > score) {
                best = r;
                score = y;
                peak = _mm256_max_pd(peak, _mm256_set1_pd(y));
            }
        }
    }
    if (best < 0) abort();
    return best;
}
#endif
