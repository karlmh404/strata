#define STRATA_COMPARE_MAIN strata_compare_main
#include "../real/compare.c"
#undef STRATA_COMPARE_MAIN
static void write_all(FILE *f, const void *data, size_t size, size_t count) {
    if (fwrite(data, size, count, f) != count) {
        perror("trace write");
        exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    Transformer model;
    Tokenizer tok;
    build_transformer(&model, argv[1]);
    build_tokenizer(&tok, argv[2], model.config.vocab_size);
    int d = model.config.dim, v = model.config.vocab_size;
    FILE *f = fopen(argv[3], "wb");
    if (!f) { perror(argv[3]); return 1; }
    int32_t header[2] = {d, v};
    write_all(f, header, sizeof(int32_t), 2);
    write_all(f, model.weights.wcls, sizeof(float), (size_t)v*d);
    for (int p = 0; p < PROMPTS; ++p) {
        int ids[256], len;
        encode(&tok, prompts[p], 1, 0, ids, &len);
        int token = ids[0];
        for (int pos = 0; pos < PAIR_STEPS; ++pos) {
            forward(&model, token, pos);
            float *x = model.state.x;
            matmul(model.state.logits, x, model.weights.wcls, d, v);
            int32_t info[3] = {p, pos, dense_winner(model.state.logits, v)};
            write_all(f, info, sizeof(int32_t), 3);
            write_all(f, x, sizeof(float), d);
            write_all(f, model.state.logits, sizeof(float), v);
            token = pos + 1 < len ? ids[pos+1] : info[2];
            if (token == 2) break;
        }
    }
    if (fclose(f)) return 1;
    free_tokenizer(&tok);
    free_transformer(&model);
    return 0;
}
