# Packed FP32 vs tiled AVX2 on Stories15M

From the repository root, run

    bash benchmarks/real/stories15m.sh

The runner uses the default 32,000-token tokenizer from llama2.c revision
350e04fe35433e6d2941dce5a1f53308f87058eb. The 512-token tokenizer belongs
to the smaller checkpoint. Both the reference source and the tokenizer are
checked before starting. On first run the script downloads the 60.8 MB
Stories15M checkpoint from https://huggingface.co/karpathy/tinyllamas and
checks its SHA-256 before use. An interrupted download can resume.
Raw results, compiler information and source hashes go under results/.

## Why test a larger checkpoint?

On an Intel N95 at commit f8448a3 (GCC 16.2.1), Stories260K produced
3.886 us per packed FP32 projection versus 3.994 us per tiled projection.
The median paired ratios were 0.975x for projection and 1.007x for
decoding, with zero observed token mismatches. The small checkpoint gave
little evidence for a practical speedup over the packed baseline.

Stories15M has 32,000 rows of 288 weights, or 9,216,000 entries. The
packed FP32 table occupies 36,864,000 bytes. The int8 table occupies
9,216,000 bytes, plus row scales, bounds and accesses to original FP32
rows. The benchmark keeps all layouts in memory and excludes packing.
The smaller table could help when access to weights limits throughput.
Changing checkpoints also changes activations and score margins, so
timings alone cannot isolate the cause of a speed difference.

## Protocol

The environment variable STRATA_PAIR_ONLY selects this shorter run in
compare.sh. Without it, the existing six-method benchmark is unchanged.

- The same six prompt strings each use at most 32 positions, including
  prompt tokens. Stop early at EOS. Repetitions give timing samples,
  not additional unique prompts.
- Before timing, check each packed FP32 logit bit for bit against the
  original matmul. Audit each tiled interval and integer dot. Require
  matching greedy tokens throughout replay and independent decoding.
- Warm up once. Alternate which method runs first in eight paired rounds.
  Time two projection replays per method per round on saved hidden states.
  Measure generation separately, including the first prediction from
  the final prompt token and excluding earlier prompt processing.
- Each selector feeds back its own generated tokens. Any divergence
  from the saved reference halts the run. The tiled path has no full
  FP32 classifier call during timed generation.
- The reported speedups are medians of within-round ratios. Values above
  one favor Strata. The projection ratio uses packed time divided by
  tiled time. The decoding ratio uses tiled throughput divided by packed
  throughput. Compare matched rows in the log to see run-to-run variation.

This tests single-threaded CPU greedy selection. It does not evaluate
sampling, reduce the number of generated tokens or establish equivalence
on arbitrary inputs. See screening.md for the arithmetic assumptions.
