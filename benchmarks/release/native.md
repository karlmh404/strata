# Compiled decision plans

The first adaptive milestone confirmed correctness on Intel N95 but
did not produce speedups: 135.50 ms vs 10.90 ms on 2,000 synthetic
integer decisions and 0.790x for the reversible head against packed FP32.

The next experiment moves the decision algebra to C. A reusable plan
compiles all pairwise score differences into nonzero terms. During a
comparison it maintains the two integer bounds incrementally when
a debt interval shrinks, without rebuilding an expression or repeating
the full bound calculation. The C API is in
`src/strata/native/necessity.h`. It supports up to 64 candidates and 64
debts; 128-bit intermediate arithmetic is sufficient for differences
of int32 coefficients times int64 values and their bounded sums.
The plan is read-only and can be reused with new independent inputs.
Refinement and exact resolution callbacks retain the same correctness
contract as the Python reference. Fusion of explicitly supplied affine
transitions is checked for int64 coefficient overflow; callers are
responsible for proving intermediate range if checked int64 sequential
behavior is required.

## Reproduce

    bash benchmarks/release/native.sh

This builds both the standalone benchmark and a shared library for
the experimental model interface. No additional Python packages or
model downloads are needed. The standalone benchmark uses 20,000
decisions over seven rounds, alternating method order. The exact
sequential baseline resolves each debt once; the stronger exact fused
baseline precompiles the same transition macro as the adaptive runtime.
The adaptive plan is precompiled, so compile/setup costs are excluded
from these per-decision timings. This is intentionally a repeated-plan
workload. An expensive synthetic primitive (a deterministic xorshift
loop) is used only to probe the overhead crossover; it is not a
claim about actual LLM reasoning. The prefix control uses stored
values and reveals bits progressively.

Development results on EPYC 9V74, GCC 14.2.0:

| Workload | Sequential ns | Fused ns | Adaptive ns | Adaptive vs fused |
| --- | ---: | ---: | ---: | ---: |
| Cheap / prefix | 242.3 | 17.6 | 118.2 | 0.149x |
| Cheap / no sharing | 304.7 | 18.3 | 122.1 | 0.149x |
| Expensive / 64 | 775.9 | 423.1 | 334.8 | 1.264x |
| Expensive / 512 | 3839.7 | 3638.4 | 2431.2 | 1.497x |
| Expensive / 512 no share | 3788.4 | 3427.6 | 2710.7 | 1.264x |

All benchmark decisions and 4,000 randomized integer tests matched,
including wide signed extremes, tie behavior and invalid callback
handling. Cheap decisions should use the fused path; an adaptive
dispatch policy and real workload calibration remain open.

## Precision group-size sweep

    bash benchmarks/release/tune_packed.sh results/release-trace.<suffix>

The packed head now supports compile-time residual groups 16, 32 and 64.
All three use the same trace, representation and certificate; only
the norm grouping changes. Development results on Stories110M:

| Group | Stored payload/FP32 | Logical payload/FP32 | Mean exact rows | Speedup vs packed FP32 |
| --- | ---: | ---: | ---: | ---: |
| 16 (previous run) | 0.942 | 0.317 | 37.24 | 0.967x |
| 32 | 0.911 | 0.291 | 279.80 | 0.799x |
| 64 | 0.895 | 0.287 | 900.40 | 0.528x |

Zero interval violations or token mismatches. Lower logical payload does
not imply lower elapsed time. The larger groups perform worse on this
CPU, so group 16 remains the default. These sequential runs are not
a hardware-counter study or an end-to-end decode benchmark.

## Model probe

The experimental model interface accepts model-generated candidate
score programs and executes them with the compiled decision plan.
The controlled natural-language tasks compare three prompts: direct
answer, textual reasoning, and a compact symbolic program. The
program is checked for exact agreement with a known expression and
also scored on the final answer. The report includes invalid outputs,
accuracy, prompt and completion tokens (as reported by the server),
server elapsed time, and native execution time including plan creation.

    python3 benchmarks/release/model_probe.py --self-test

The self-test checks 100 reference programs against exhaustive
integer answers. To run with a separately started, compatible local
chat model server (no remote endpoints or paid APIs):

    python3 benchmarks/release/model_probe.py --model MODEL_ID --cases 12

The probe calls only the loopback HTTP endpoint, default
127.0.0.1:8080. No local chat model server was available for development;
only the reference-program self-test was executed. This is not a
modification of transformer internals and not evidence of token savings.
The program prompt is longer and may also generate more tokens than
the direct-answer control. All invalid/inaccurate outputs must remain
in the denominator when assessing token efficiency.

## N95 reproduction and local-model pilot

The Intel N95 run at a5e16b4 reproduced the decision tests and
measured 1.404x, 1.434x and 1.330x against the fused baseline on
the expensive 64, expensive 512 and expensive no-sharing workloads.
Cheap cases remained slower (0.188x and 0.271x).
The same Stories110M trace confirmed 0.784x, 0.750x and 0.639x for
reversible groups 16, 32 and 64 versus packed FP32, respectively.
Group 16 remains the default. These are separate controlled experiments,
not language model token savings or end-to-end inference improvements.

The pilot extends the model probe with a fourth control: a model emits
only two contrast expressions (B-A and C-A) instead of all three
candidate score expressions. This is the first test of explicitly
representing cancellation at the model output boundary. A correct
contrast program is independently checked against the known gold
differences. The native runtime executes the relative score program
with A anchored at zero. The textual comparison prompt requests the
shortest exact calculation, rather than forcing long reasoning.

    # Arch Linux: install llama-cpp using the system package manager.
    bash benchmarks/release/model_pilot.sh

This downloads the official Qwen2.5-1.5B-Instruct Q4_K_M GGUF (1.12 GB)
from a pinned repository revision, checks SHA-256, builds the native
runtime, and runs an eight-case, four-prompt pilot on a temporary
loopback-only CPU server. Set STRATA_CASES to change the number of cases.
The default four CPU threads and 2048-token context target the N95.
The server is stopped on exit. Each raw request, output, token usage,
correctness, program fidelity and native execution cost is saved in
a local ignored JSONL file; summary and server logs are saved alongside.
Invalid, incorrect and truncated outputs are counted in the denominator.
The benchmark is intentionally small and narrowly structured. Comparing
program emission against text does not isolate a breakthrough or prove
general reasoning improvement, and the model's internal output projection
is still the standard llama.cpp implementation. The actual model run
must occur on the user's machine; development verified 200 reference
program decisions and mocked HTTP/JSONL plumbing only.
