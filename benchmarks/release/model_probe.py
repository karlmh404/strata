"""Measure model-produced decision programs against text reasoning.

Requires an explicitly started local OpenAI-compatible inference server.
This controlled task measures program generation, not transformer internals.
"""
import argparse
import ctypes as C
import http.client
import json
import random
import re
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit


class Interval(C.Structure):
    _fields_ = [("lo", C.c_int64), ("hi", C.c_int64)]


class Stats(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in
                ("comparisons", "refinements", "exact_calls", "terms")]


REFINE = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.POINTER(Interval))
RESOLVE = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.POINTER(C.c_int64))


class Native:
    def __init__(self, path):
        self.lib = C.CDLL(str(path.resolve()))
        self.lib.st_plan_create.argtypes = [C.c_size_t, C.c_size_t,
                                            C.POINTER(C.c_int64), C.POINTER(C.c_int32)]
        self.lib.st_plan_create.restype = C.c_void_p
        self.lib.st_plan_destroy.argtypes = [C.c_void_p]
        self.lib.st_plan_destroy.restype = None
        self.lib.st_choose.argtypes = [C.c_void_p, C.POINTER(Interval),
                                       REFINE, RESOLVE, C.c_void_p, C.POINTER(Stats)]
        self.lib.st_choose.restype = C.c_int

    def choose(self, rows, values):
        n = len(values)
        constants = (C.c_int64 * len(rows))(*(r[0] for r in rows))
        coeff = (C.c_int32 * (n * len(rows)))(*(a for r in rows for a in r[1:]))
        plan = self.lib.st_plan_create(len(rows), n, constants, coeff)
        if not plan:
            raise RuntimeError("Plan allocation failed")
        bounds = (Interval * n)(*(Interval(0, 1023) for _ in values))
        stats = Stats()

        @RESOLVE
        def exact(_, k, result):
            result[0] = values[k]
            return 0

        @REFINE
        def refine(_, k, interval):
            b = interval.contents
            if b.hi - b.lo < 16:
                return 0
            mid = (b.lo + b.hi) // 2
            if values[k] <= mid:
                b.hi = mid
            else:
                b.lo = mid + 1
            return 1

        try:
            winner = self.lib.st_choose(plan, bounds, refine, exact, None, C.byref(stats))
            if winner < 0:
                raise RuntimeError("Native decision failed")
            return winner, stats
        finally:
            self.lib.st_plan_destroy(plan)


def cases(count):
    rng = random.Random(4201)
    names = ("fuel", "handling", "inspection", "transport")
    for _ in range(count):
        values = [rng.randrange(100, 1000) for _ in names]
        shared = [rng.randrange(1, 5) for _ in names]
        rows = [[rng.randrange(50, 900)] + [c + rng.randrange(0, 4)
                for c in shared] for _ in range(3)]
        question = "Unit costs: " + ", ".join(f"{n}={v}" for n, v in zip(names, values)) + ".\n"
        for label, row in zip("ABC", rows):
            question += (f"Option {label}: fixed cost {row[0]}, plus "
                         + ", ".join(f"{m} units of {n}" for n, m in zip(names, row[1:]))
                         + ".\n")
        question += "Which option has the lowest total cost? Ties favor the earliest letter."
        exact = [r[0]+sum(a*v for a, v in zip(r[1:], values)) for r in rows]
        yield question, rows, values, min(range(3), key=exact.__getitem__)


def parse_program(text):
    rows = json.loads(text.strip())
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("Expected three rows")
    if any(not isinstance(r, list) or len(r) != 5 or
           any(type(a) is not int or abs(a) > 10000 for a in r) for r in rows):
        raise ValueError("Invalid program")
    return rows


def completion(url, model, prompt, limit):
    uri = urlsplit(url)
    if uri.scheme != "http" or uri.hostname not in ("127.0.0.1", "::1") or uri.username:
        raise ValueError("Only a local loopback HTTP server is supported")
    conn = http.client.HTTPConnection(uri.hostname, uri.port or 8080, timeout=300)
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": limit, "stream": False}
    start = perf_counter()
    try:
        conn.request("POST", uri.path.rstrip("/") + "/v1/chat/completions",
                     json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"Local server HTTP {response.status}: {data[:500]!r}")
        result = json.loads(data)
    finally:
        conn.close()
    elapsed = perf_counter() - start
    usage = result.get("usage", {})
    p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if type(p) is not int or type(c) is not int or min(p, c) < 0:
        raise RuntimeError("Local server did not report valid token usage")
    return result["choices"][0]["message"]["content"] or "", p, c, elapsed


PROMPTS = {
    "direct": "\nReturn only the letter of the lowest-cost option.",
    "text": "\nShow your calculations, then finish with FINAL: A, B, or C.",
    "strata": ("\nDo not calculate totals. Return only JSON: three rows in A,B,C order, "
               "each [fixed_cost, fuel_units, handling_units, inspection_units, transport_units]. "
               "An exact external runtime will choose the minimum."),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--model")
    p.add_argument("--library", type=Path, default=Path("build/libstrata-necessity.so"))
    p.add_argument("--cases", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.cases < 1 or args.max_tokens < 1:
        p.error("Positive cases and token limit required")
    native = Native(args.library)
    if args.self_test:
        for _, rows, values, winner in cases(100):
            assert parse_program(json.dumps(rows)) == rows
            assert native.choose(rows, values)[0] == winner
        print("Model probe self-test: 100 reference programs, zero decision mismatches")
        return
    if not args.model:
        p.error("--model required unless running --self-test")
    totals = {m: {"correct": 0, "valid": 0, "prompt": 0, "completion": 0,
                  "seconds": 0.0, "native_seconds": 0.0, "program_exact": 0} for m in PROMPTS}
    for i, (q, gold, values, winner) in enumerate(cases(args.cases)):
        modes = list(PROMPTS)
        modes = modes[i % 3:] + modes[:i % 3]
        for mode in modes:
            text, prompt, generated, seconds = completion(
                args.url, args.model, q + PROMPTS[mode], args.max_tokens)
            t = totals[mode]
            t["prompt"] += prompt
            t["completion"] += generated
            t["seconds"] += seconds
            try:
                if mode == "strata":
                    rows = parse_program(text)
                    t["program_exact"] += rows == gold
                    start = perf_counter()
                    answer, _ = native.choose(rows, values)
                    t["native_seconds"] += perf_counter() - start
                else:
                    pattern = r"\s*([ABC])\s*" if mode == "direct" else r"FINAL:\s*([ABC])\s*\.?\s*$"
                    hit = re.fullmatch(pattern, text) if mode == "direct" else re.search(pattern, text)
                    if not hit:
                        raise ValueError("No valid final answer")
                    answer = "ABC".index(hit.group(1))
                t["valid"] += 1
                t["correct"] += answer == winner
            except (ValueError, TypeError):
                pass
            print(f"{i+1}/{args.cases} {mode}: {generated} completion tokens", flush=True)
    print(json.dumps({"cases": args.cases, "model": args.model, "results": totals}, indent=2))
    print("Server-reported tokens; controlled cost tasks, not general reasoning. "
          "Compare accuracy and prompt+completion totals, not completion alone.")


if __name__ == "__main__":
    main()
