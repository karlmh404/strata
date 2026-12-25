# Stories42M scaling experiment

Run:

    bash benchmarks/real/stories42m.sh

This experiment compares tiled AVX2 screening against
packed FP32 on a larger pretrained language model.

The benchmark audits numerical intervals and compares
independent greedy generation before reporting paired
projection and decoding speedups.

Model checksums and compiler information are recorded
alongside the raw benchmark results.

The checkpoint is downloaded separately and is not
included in the repository.
