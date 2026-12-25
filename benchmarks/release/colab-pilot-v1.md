# First hosted model pilot: failure analysis

Qwen2.5-1.5B-Instruct, revision
8ee93c2720648b8ffbb4942ceed829eb72978c29, FP16, Tesla T4, transformers
5.24.1, PyTorch 2.14.1+cu130, 16 cases, 64 model requests.
The original strict report is preserved in the user-provided
`strata-colab-9hflrp3l.zip`. All 64 case identifiers, questions and gold
answers were independently checked against the source benchmark.

| Mode | Strict correct | Strict valid | Completion tokens | Prompt + completion |
| --- | ---: | ---: | ---: | ---: |
| Direct | 0/16 | 0/16 | 7905 | 10879 |
| Text | 8/16 | 15/16 | 7732 | 10914 |
| Full program | 0/16 | 0/16 | 933 | 4435 |
| Contrast program | 0/16 | 0/16 | 915 | 4833 |

The strict experiment failed for program modes: the model often
returned one fenced JSON block and represented integers as strings.
A narrow, post-hoc syntax normalization accepts exactly one complete
JSON fence and canonical decimal integer strings. Explicit terminal
answer labels in plain, bold, or boxed form are accepted for both
text baselines. No answer inference, gold substitution, repaired
coefficients or arithmetic corrections are permitted.

Replay using the native C engine:

    bash benchmarks/release/native.sh
    python benchmarks/release/replay_pilot.py strata-colab-9hflrp3l.zip

| Mode | Normalized valid | Normalized correct | Exact program |
| --- | ---: | ---: | ---: |
| Direct | 14/16 | 8/16 | N/A |
| Text | 15/16 | 8/16 | N/A |
| Full program | 12/16 | 12/16 | 11/16 |
| Contrast program | 12/16 | 6/16 | 0/16 |

Full-program generation used 87.9% fewer completion tokens and 59.4%
fewer total tokens than the original concise-text prompt. The
post-hoc normalization recovers a promising signal but does not
constitute a prospective accuracy or speedup result. No native
program execution occurred in the original model timings; replay
execution is separate. The model frequently failed to subtract the
coefficients correctly for contrast programs, even when valid JSON
was recovered. We therefore do not ask it to do that subtraction
in the new inheritance representation.

The follow-up pilot uses a fresh random seed, shuffled option/field
order, an additional direct numerical totals control, and a new
program format. A null value in B or C means "inherit the value of
the corresponding field in A"; the native plan performs cancellation
after expansion. This representation allows full literal rows too,
so record the number of inherited fields and exact program fidelity.
The inheritance prompt may cost more input tokens; report both
completion and total tokens. Since this synthetic task is solvable by
a deterministic parser, it measures model-produced program fidelity
and overhead, not general intelligence or novelty. A robust future
test must use broader tasks, stronger models, and matched tool/program
baselines.
