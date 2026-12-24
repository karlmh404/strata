#define main llama2_original_main
#include "run.c"
#undef main

#include <float.h>
#include <stdint.h>

typedef struct {
    int vocab;
    int dim;
    float *weights;
    int8_t *coarse;
    int16_t *query;
    double *approximate;
    double weight_bound;
    double weight_step;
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

static Strata strata_create(float *weights, int vocab, int dim) {
    if (dim < 1 || dim > 2048 || vocab < 1) {
        exit(EXIT_FAILURE);
    }

    Strata s = {0};

    s.vocab = vocab;
    s.dim = dim;
    s.weights = weights;

    size_t count = (size_t)vocab * dim;

    s.coarse = malloc(count * sizeof(int8_t));
    s.query = malloc(dim * sizeof(int16_t));
    s.approximate = malloc(vocab * sizeof(double));

    if (!s.coarse || !s.query || !s.approximate) {
        exit(EXIT_FAILURE);
    }

    s.weight_bound = power_bound(weights, count);
    s.weight_step = s.weight_bound / 128.0;

    for (size_t i = 0; i < count; ++i) {
        s.coarse[i] = quantize(
            weights[i],
            s.weight_step,
            127
        );
    }

    return s;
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

static int strata_select(Strata *s, float *x, int *evaluated) {
    double x_bound = power_bound(x, s->dim);
    double x_step = x_bound / 32768.0;

    for (int j = 0; j < s->dim; ++j) {
        s->query[j] = quantize(x[j], x_step, 32767);
    }

    double d = s->dim;

    double quantization_error = d * (
        s->weight_step * x_bound +
        x_step * s->weight_bound
    );

    double rounding_error =
        4.0 * d * d * FLT_EPSILON *
        x_bound * s->weight_bound +
        4.0 * d * FLT_MIN;

    double error = nextafter(
        quantization_error + rounding_error,
        INFINITY
    );

    int seed = 0;

    for (int i = 0; i < s->vocab; ++i) {
        int64_t accumulator = 0;

        for (int j = 0; j < s->dim; ++j) {
            accumulator +=
                (int64_t)s->coarse[(size_t)i * s->dim + j]
                * s->query[j];
        }

        s->approximate[i] =
            accumulator * s->weight_step * x_step;

        if (s->approximate[i] > s->approximate[seed]) {
            seed = i;
        }
    }

    int best = seed;
    float best_score = exact_score(s, x, seed);

    *evaluated = 1;

    for (int i = 0; i < s->vocab; ++i) {
        if (i == seed) continue;

        double upper = nextafter(
            s->approximate[i] + error,
            INFINITY
        );

        if (upper < best_score) continue;

        if (upper == best_score && i > best) continue;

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

int main(int argc, char **argv) {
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
    printf("Mean candidates: %.4f\n", (double)candidates / queries);

    printf(
        "Elimination:     %.4f%%\n",
        100.0 * (
            1.0 - (double)candidates /
            ((double)queries * s.vocab)
        )
    );

    free(s.coarse);
    free(s.query);
    free(s.approximate);

    free_tokenizer(&tokenizer);
    free_transformer(&model);

    return mismatches != 0;
}
