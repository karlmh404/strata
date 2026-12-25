# Second hosted pilot: failed prospective replication

Qwen2.5-1.5B-Instruct, FP16, Tesla T4, seed 9347, shuffled option/field
order; 16 cases, 80 model requests. Question text and expected answers
in all 80 records were independently verified against the source
generator. Source hash matched the archived environment.

| Method | Correct | Valid | Completion | Total |
| --- | ---: | ---: | ---: | ---: |
| Direct | 2/16 | 16/16 | 32 | 3213 |
| Text | 8/16 | 13/16 | 7400 | 10581 |
| Totals | 0/16 | 0/16 | 8004 | 11537 |
| Full program | 2/16 | 2/16 | 911 | 4412 |
| Inheritance | 4/16 | 12/16 | 951 | 6052 |

No full or inherited program exactly matched the correct program.
Only one field was inherited across the entire inheritance experiment.
The model confused positional field order, sometimes supplied labels
instead of numeric constants, and produced structurally valid but
incorrect values. The direct answer prompt output B 11 times and C
5 times; the gold labels were A 11 times, B twice and C three times.
The short output was not useful; the savings do not meet the accuracy
requirement. This prospective run overrides the optimistic
post-hoc interpretation of pilot v1. No rescue normalization was applied.

The next experiment moves away from generated cost tables to a fixed
sample of the public GSM8K test split. Literal arithmetic expressions
are a strong ordinary program-assisted baseline; source-reference
expressions test whether avoiding copying quantities helps. Both use
the same restricted, exact rational evaluator and record eager versus
common-subexpression-memoized operation counts. This experiment is
not the native C vocabulary kernel and does not change model internals.
Program-aided reasoning is established prior art; the test does not
assert novelty. Benchmark contamination, small sample size, prompt
overhead, and expression-language limitations must be considered.
