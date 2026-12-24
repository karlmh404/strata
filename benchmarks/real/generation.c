#include <time.h>

static int strata_skip_classifier = 0;
static double dense_projection_time = 0.0;

static double strata_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);

    return t.tv_sec + t.tv_nsec * 1e-9;
}

#define STRATA_ENGINE_SOURCE "strata_upstream.c"
#define STRATA_EMBEDDED
#include "projection.c"

enum { STEPS = 128 };

typedef struct {
    int tokens[STEPS];
    int count;
    int generated;
    size_t candidates;
    double elapsed;
    double projection;
    double decode;
} Trace;

static Trace generate_trace(
    Transformer *model,
    Strata *strata,
    int *prompt,
    int prompt_length,
    int enabled
) {
    Trace trace = {0};

    strata_skip_classifier = enabled;
    dense_projection_time = 0.0;

    int token = prompt[0];

    int steps = model->config.seq_len < STEPS
        ? model->config.seq_len : STEPS;

    for (int pos = 0; pos < steps; ++pos) {
        double start = strata_clock();

        float *logits = forward(model, token, pos);

        double selection_start = strata_clock();

        int evaluated = strata->vocab;

        int next = enabled
            ? strata_select(
                strata,
                model->state.x,
                NULL,
                &evaluated
            )
            : dense_winner(logits, strata->vocab);

        double end = strata_clock();

        trace.elapsed += end - start;
        trace.projection += end - selection_start;

        trace.tokens[trace.count++] = next;
        trace.candidates += evaluated;

        if (pos + 1 >= prompt_length) {
            trace.decode += end - start;
            ++trace.generated;
        }

        token = pos + 1 < prompt_length
            ? prompt[pos + 1] : next;

        if (token == 2) break;
    }

    trace.projection += dense_projection_time;

    return trace;
}

static int compare_traces(const Trace *a, const Trace *b) {
    int mismatches = abs(a->count - b->count);

    int count = a->count < b->count
        ? a->count : b->count;

    for (int i = 0; i < count; ++i) {
        if (a->tokens[i] != b->tokens[i]) {
            ++mismatches;
        }
    }

    return mismatches;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s model tokenizer\n", argv[0]);
        return 2;
    }

    if (FLT_RADIX != 2 || FLT_MANT_DIG != 24 ||
        DBL_MANT_DIG != 53 || FLT_EVAL_METHOD != 0 ||
        fegetround() != FE_TONEAREST) {
        fprintf(stderr, "Unsupported floating-point environment\n");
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

    Strata strata = strata_create(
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

    double dense_time = 0.0;
    double strata_time = 0.0;

    double dense_projection = 0.0;
    double strata_projection = 0.0;

    double dense_decode = 0.0;
    double strata_decode = 0.0;

    size_t decisions = 0;
    size_t generated = 0;
    size_t candidates = 0;

    int mismatches = 0;
    int sequences = 0;

    for (int round = -1; round < 3; ++round) {
        for (size_t p = 0; p < sizeof(prompts) / sizeof(prompts[0]); ++p) {
            int tokens[256];
            int length = 0;

            encode(
                &tokenizer,
                prompts[p],
                1, 0,
                tokens,
                &length
            );

            Trace dense;
            Trace adaptive;

            if ((round + (int)p) % 2 == 0) {
                dense = generate_trace(
                    &model, &strata, tokens, length, 0
                );

                adaptive = generate_trace(
                    &model, &strata, tokens, length, 1
                );
            } else {
                adaptive = generate_trace(
                    &model, &strata, tokens, length, 1
                );

                dense = generate_trace(
                    &model, &strata, tokens, length, 0
                );
            }

            mismatches += compare_traces(&dense, &adaptive);

            if (round < 0) continue;

            ++sequences;

            dense_time += dense.elapsed;
            strata_time += adaptive.elapsed;

            dense_projection += dense.projection;
            strata_projection += adaptive.projection;

            dense_decode += dense.decode;
            strata_decode += adaptive.decode;

            decisions += adaptive.count;
            generated += adaptive.generated;
            candidates += adaptive.candidates;
        }
    }

    printf("Strata independent generation experiment\n");
    printf("----------------------------------------\n");

    printf("Sequences:          %d\n", sequences);
    printf("Decisions:          %zu\n", decisions);
    printf("Generated tokens:   %zu\n", generated);
    printf("Token mismatches:   %d\n", mismatches);

    printf(
        "Mean candidates:    %.4f\n",
        (double)candidates / decisions
    );

    printf(
        "Elimination:        %.4f%%\n",
        100.0 * (1.0 - (double)candidates /
            ((double)decisions * strata.vocab))
    );

    printf("\n");

    printf(
        "Dense projection:   %.6f ms/step\n",
        1000.0 * dense_projection / decisions
    );

    printf(
        "Strata projection:  %.6f ms/step\n",
        1000.0 * strata_projection / decisions
    );

    printf(
        "Projection speedup: %.4fx\n",
        dense_projection / strata_projection
    );

    printf("\n");

    printf(
        "Dense decode:       %.2f tokens/s\n",
        generated / dense_decode
    );

    printf(
        "Strata decode:      %.2f tokens/s\n",
        generated / strata_decode
    );

    printf(
        "Decode speedup:     %.4fx\n",
        dense_decode / strata_decode
    );

    printf(
        "Overall speedup:    %.4fx\n",
        dense_time / strata_time
    );

    strata_free(&strata);
    free_tokenizer(&tokenizer);
    free_transformer(&model);

    return mismatches != 0;
}
