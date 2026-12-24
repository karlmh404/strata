#define main llama2_original_main
#ifndef STRATA_ENGINE_SOURCE
#define STRATA_ENGINE_SOURCE "run.c"
#endif
#include STRATA_ENGINE_SOURCE
#undef main

#include <float.h>
#include <stdint.h>
#include <fenv.h>

typedef struct {
    int vocab;
    int dim;
    float *weights;
    int8_t *coarse;
    int16_t *query;
    double *approximate;
    int groups;
    double *row_step;
    double *residual;
    int *coarse_l1;
    double *upper;
} Strata;

static double power_bound(const float *values, size_t count) {
    double maximum = 0.0;

    for (size_t i = 0; i < count; ++i) {
        double value = fabs((double)values[i]);

        if (!isfinite(value) || value > 1048576.0) {
            fprintf(stderr, "Unsupported input range\n");
            exit(EXIT_FAILURE);
        }

        if (value > maximum) {
            maximum = value;
        }
    }

    if (maximum == 0.0) {
        return 1.0;
    }

    int exponent;
    frexp(maximum, &exponent);

    return ldexp(1.0, exponent);
}

static int quantize(double value, double step, int limit) {
    double q = round(value / step);

    if (q > limit) q = limit;
    if (q < -limit) q = -limit;

    return (int)q;
}

enum { GROUP = 16, MAX_GROUPS = 128 };

static size_t bound_violations = 0;

static double up(double value) {
    return nextafter(value, INFINITY);
}

static Strata strata_create(float *weights, int vocab, int dim) {
    if (dim < 1 || dim > 2048 || vocab < 1) {
        exit(EXIT_FAILURE);
    }

    Strata s = {0};
    s.vocab = vocab;
    s.dim = dim;
    s.weights = weights;
    s.groups = (dim + GROUP - 1) / GROUP;

    size_t count = (size_t)vocab * dim;
    size_t groups = (size_t)vocab * s.groups;

    s.coarse = malloc(count * sizeof(int8_t));
    s.query = malloc(dim * sizeof(int16_t));
    s.approximate = malloc(vocab * sizeof(double));
    s.upper = malloc(vocab * sizeof(double));
    s.row_step = malloc(vocab * sizeof(double));
    s.residual = calloc(groups, sizeof(double));
    s.coarse_l1 = calloc(groups, sizeof(int));

    if (!s.coarse || !s.query || !s.approximate ||
        !s.upper || !s.row_step || !s.residual || !s.coarse_l1) {
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < vocab; ++i) {
        size_t row = (size_t)i * dim;

        double step = power_bound(weights + row, dim) / 128.0;
        s.row_step[i] = step;

        for (int j = 0; j < dim; ++j) {
            size_t k = row + j;
            size_t g = (size_t)i * s.groups + j / GROUP;

            int q = quantize(weights[k], step, 127);
            s.coarse[k] = q;

            double r = up(fabs((double)weights[k] - q * step));

            if (r > s.residual[g]) {
                s.residual[g] = r;
            }

            s.coarse_l1[g] += abs(q);
        }
    }

    return s;
}

static void strata_free(Strata *s) {
    free(s->coarse);
    free(s->query);
    free(s->approximate);
    free(s->upper);
    free(s->row_step);
    free(s->residual);
    free(s->coarse_l1);
}

static int dense_winner(const float *logits, int vocab) {
    int best = 0;

    for (int i = 1; i < vocab; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }

    return best;
}

static float exact_score(Strata *s, float *x, int token) {
    float score;

    matmul(
        &score,
        x,
        s->weights + (size_t)token * s->dim,
        s->dim,
        1
    );

    return score;
}

static int strata_select(
    Strata *s, float *x, const float *logits, int *evaluated
) {
    double x_bound = power_bound(x, s->dim);
    double x_step = x_bound / 32768.0;

    double magnitude[MAX_GROUPS] = {0};
    double x_error[MAX_GROUPS] = {0};

    for (int j = 0; j < s->dim; ++j) {
        int g = j / GROUP;
        int q = quantize(x[j], x_step, 32767);
        s->query[j] = q;

        magnitude[g] = up(magnitude[g] + fabs((double)x[j]));

        double r = up(fabs((double)x[j] - q * x_step));

        if (r > x_error[g]) {
            x_error[g] = r;
        }
    }

    int seed = 0;
    double d = s->dim;

    for (int i = 0; i < s->vocab; ++i) {
        int64_t accumulator = 0;
        double step = s->row_step[i];

        for (int j = 0; j < s->dim; ++j) {
            accumulator +=
                (int64_t)s->coarse[(size_t)i * s->dim + j]
                * s->query[j];
        }

        double approximate = accumulator * step * x_step;
        double error = 0.0;

        for (int g = 0; g < s->groups; ++g) {
            size_t k = (size_t)i * s->groups + g;

            double w_term = up(s->residual[k] * magnitude[g]);

            double x_term = up(
                (s->coarse_l1[k] * step) * x_error[g]
            );

            error = up(error + up(w_term + x_term));
        }

        double rounding = up(
            4.0 * d * d * FLT_EPSILON *
            (step * 128.0) * x_bound + 4.0 * d * FLT_MIN
        );

        error = up(error + rounding);

        s->approximate[i] = approximate;
        s->upper[i] = up(approximate + error);

        double lower = nextafter(approximate - error, -INFINITY);

        if (logits && (!isfinite(logits[i]) ||
            logits[i] < lower || logits[i] > s->upper[i])) {
            ++bound_violations;
        }

        if (approximate > s->approximate[seed]) {
            seed = i;
        }
    }

    int best = seed;
    float best_score = exact_score(s, x, seed);
    *evaluated = 1;

    for (int i = 0; i < s->vocab; ++i) {
        if (i == seed) continue;
        if (s->upper[i] < best_score) continue;
        if (s->upper[i] == best_score && i > best) continue;

        float score = exact_score(s, x, i);

        ++*evaluated;

        if (score > best_score ||
            (score == best_score && i < best)) {
            best = i;
            best_score = score;
        }
    }

    return best;
}

static int self_test(void) {
    int dimensions[] = {1, 15, 16, 17, 64, 127, 2048};
    int cases = 0;
    int mismatches = 0;

    for (size_t n = 0; n < sizeof(dimensions) / sizeof(int); ++n) {
        int d = dimensions[n];
        float w[7 * 2048];
        float x[2048];
        float logits[7];

        for (int mode = 0; mode < 5; ++mode) {
            int exponent = mode == 3 ? -145 : mode == 4 ? 12 : -7;

            for (int i = 0; i < 7 * d; ++i) {
                w[i] = ldexpf(
                    (float)((i * 73 + 19) % 255 - 127),
                    exponent
                );
            }

            if (mode == 2) {
                for (int i = 1; i < 7; ++i) {
                    memcpy(w + i * d, w, d * sizeof(float));
                }
            }

            for (int j = 0; j < d; ++j) {
                x[j] = mode == 1 ? 0.0f :
                    ldexpf(
                        (float)((j * 31 + 17) % 255 - 127),
                        exponent
                    );
            }

            Strata s = strata_create(w, 7, d);
            matmul(logits, x, w, d, 7);

            int evaluated;
            int actual = strata_select(&s, x, logits, &evaluated);

            mismatches += actual != dense_winner(logits, 7);
            ++cases;

            strata_free(&s);
        }
    }

    printf("Adversarial cases: %d\n", cases);
    printf("Token mismatches:  %d\n", mismatches);
    printf("Bound violations:  %zu\n", bound_violations);

    return mismatches != 0 || bound_violations != 0;
}

#ifndef STRATA_EMBEDDED
int main(int argc, char **argv) {
    if (FLT_RADIX != 2 || FLT_MANT_DIG != 24 ||
        DBL_MANT_DIG != 53 || FLT_EVAL_METHOD != 0 ||
        fegetround() != FE_TONEAREST) {
        fprintf(stderr, "Unsupported floating-point environment\n");
        return 2;
    }

    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) {
        return self_test();
    }

    if (argc != 3) {
        fprintf(stderr, "Usage: %s model tokenizer\n", argv[0]);
        return 2;
    }

    Transformer model;
    Tokenizer tokenizer;

    build_transformer(&model, argv[1]);

    build_tokenizer(
        &tokenizer,
        argv[2],
        model.config.vocab_size
    );

    Strata s = strata_create(
        model.weights.wcls,
        model.config.vocab_size,
        model.config.dim
    );

    char *prompts[] = {
        "Once upon a time",
        "There was a little girl",
        "One day",
        "A small dog",
        "The boy went outside",
        "It was raining"
    };

    size_t queries = 0;
    size_t candidates = 0;
    size_t mismatches = 0;

    for (size_t p = 0; p < sizeof(prompts) / sizeof(prompts[0]); ++p) {
        int tokens[256];
        int n_tokens = 0;

        encode(&tokenizer, prompts[p], 1, 0, tokens, &n_tokens);

        int token = tokens[0];

        for (int pos = 0; pos < 128; ++pos) {
            float *logits = forward(&model, token, pos);

            int expected = dense_winner(logits, s.vocab);

            int evaluated;
            int actual = strata_select(
                &s,
                model.state.x,
                logits,
                &evaluated
            );

            ++queries;
            candidates += evaluated;

            if (actual != expected) {
                ++mismatches;

                fprintf(
                    stderr,
                    "Mismatch at prompt %zu position %d: %d != %d\n",
                    p, pos, actual, expected
                );
            }

            token = pos + 1 < n_tokens
                ? tokens[pos + 1]
                : expected;

            if (token == 2) break;
        }
    }

    printf("Strata pretrained model experiment\n");
    printf("----------------------------------\n");
    printf("Vocabulary:      %d\n", s.vocab);
    printf("Dimensions:      %d\n", s.dim);
    printf("Queries:         %zu\n", queries);
    printf("Mismatches:      %zu\n", mismatches);
    printf("Bound violations:%zu\n", bound_violations);
    printf("Mean candidates: %.4f\n", (double)candidates / queries);

    printf(
        "Elimination:     %.4f%%\n",
        100.0 * (
            1.0 - (double)candidates /
            ((double)queries * s.vocab)
        )
    );

    strata_free(&s);

    free_tokenizer(&tokenizer);
    free_transformer(&model);

    return mismatches != 0 || bound_violations != 0;
}

#endif
