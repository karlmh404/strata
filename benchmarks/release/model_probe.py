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


def cases(count, seed=4201, shuffle=False):
    rng = random.Random(seed)
    names = ("fuel", "handling", "inspection", "transport")
    for _ in range(count):
        values = [rng.randrange(100, 1000) for _ in names]
        shared = [rng.randrange(1, 5) for _ in names]
        rows = [[rng.randrange(50, 900)] + [c + rng.randrange(0, 4)
                for c in shared] for _ in range(3)]
        question = "Unit costs: " + ", ".join(f"{n}={v}" for n, v in zip(names, values)) + ".\n"
        options = list(zip("ABC", rows))
        if shuffle:
            rng.shuffle(options)
        for label, row in options:
            fields = list(zip(names, row[1:]))
            if shuffle:
                rng.shuffle(fields)
            question += (f"Option {label}: fixed cost {row[0]}, plus "
                         + ", ".join(f"{m} units of {n}" for n, m in fields)
                         + ".\n")
        question += "Which option has the lowest total cost? Ties favor the earliest letter."
        exact = [r[0]+sum(a*v for a, v in zip(r[1:], values)) for r in rows]
        yield question, rows, values, min(range(3), key=exact.__getitem__)


def json_payload(text):
    """Allow a single complete JSON fence; never recover missing data."""
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\s*```", text, re.S | re.I)
    return json.loads(fence.group(1).strip() if fence else text)


def number(value, limit=10000):
    if type(value) is str and re.fullmatch(r"-?(0|[1-9][0-9]*)", value):
        value = int(value)
    if type(value) is not int or abs(value) > limit:
        raise ValueError("Invalid integer")
    return value


def parse_program(text, count=3):
    rows = json_payload(text)
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError(f"Expected {count} rows")
    if any(not isinstance(r, list) or len(r) != 5 for r in rows):
        raise ValueError("Invalid program shape")
    return [[number(v) for v in r] for r in rows]


def parse_inheritance(text):
    """Null in B/C is a reference to the same field of A, not zero."""
    rows = json_payload(text)
    if not isinstance(rows, list) or len(rows) != 3 or any(
            not isinstance(r, list) or len(r) != 5 for r in rows):
        raise ValueError("Invalid inheritance program shape")
    base = [number(v) for v in rows[0]]
    inherited = sum(v is None for r in rows[1:] for v in r)
    return [base] + [[base[j] if v is None else number(v)
                     for j, v in enumerate(r)] for r in rows[1:]], inherited


def parse_answer(text, mode):
    if mode == "totals":
        values = json_payload(text)
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError("Expected three costs")
        costs = [number(v, 10**9) for v in values]
        return min(range(3), key=costs.__getitem__)
    # Only an explicit terminal answer: plain label, bold or boxed.
    # No inference from computed totals or the expected answer.
    pattern = (r"(?:^|\n|\banswer is\s+|\banswer is:\s*)"
               r"(?:FINAL:\s*)?(?:\\boxed\{([ABC])\}|\*\*([ABC])\*\*|([ABC]))\.?\s*$")
    hit = re.search(pattern, text.strip())
    if not hit:
        raise ValueError("No explicit terminal answer")
    return "ABC".index(next(v for v in hit.groups() if v is not None))


def contrasts(rows):
    return [[a-b for a, b in zip(row, rows[0])] for row in rows[1:]]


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
    choice = result["choices"][0]
    return choice["message"]["content"] or "", p, c, elapsed, choice.get("finish_reason")


PROMPTS = {
    "direct": "\nAnswer with one letter only (A, B, or C). Do not show any calculation. Example answer: B",
    "text": "\nUse the shortest exact calculation; cancel shared costs when helpful. Finish with FINAL: A, B, or C.",
    "strata": ("\nDo not calculate totals. Return only JSON: three rows in A,B,C order, "
               "each [fixed_cost, fuel_units, handling_units, inspection_units, transport_units]. "
               "An exact external runtime will choose the minimum."),
    "totals": ("\nCalculate the three total costs in A,B,C order. Return only a JSON array "
               "of three integers, for example [1000,2000,3000]. An external runtime selects the minimum."),
    "inherit": ("\nCopy the options into a JSON array of three rows in A,B,C order. Each row is "
                "[fixed_cost,fuel_units,handling_units,inspection_units,transport_units]. "
                "Do not multiply or subtract. In B and C, use null for any field equal to the same "
                "field of A; otherwise copy the actual number. "
                "Example: A=[100,2,3,4,5], B=[120,2,3,4,6], C=[100,1,3,4,5] "
                "becomes [[100,2,3,4,5],[120,null,null,null,6],[null,1,null,null,null]]. "
                "Return only JSON."),
    "contrast": ("\nDo not calculate totals. Return only JSON: two rows representing B minus A "
                 "and C minus A respectively. Each row is [difference in fixed_cost, fuel_units, "
                 "handling_units, inspection_units, transport_units], subtracting the corresponding "
                 "coefficient of A from B or C, not multiplying by unit costs. "
                 "An exact external runtime will choose the minimum."),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--model")
    p.add_argument("--library", type=Path, default=Path("build/libstrata-necessity.so"))
    p.add_argument("--cases", type=int, default=12)
    p.add_argument("--seed", type=int, default=4201)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--modes", default="direct,text,totals,strata,inherit")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--output", type=Path, help="New per-request JSONL audit file")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.cases < 1 or args.max_tokens < 1:
        p.error("Positive cases and token limit required")
    modes_selected = args.modes.split(",")
    if not modes_selected or len(set(modes_selected)) != len(modes_selected) or any(
            m not in PROMPTS for m in modes_selected):
        p.error("Unknown or duplicate mode")
    native = Native(args.library)
    if args.self_test:
        for _, rows, values, winner in cases(100):
            assert parse_program(json.dumps(rows)) == rows
            assert native.choose(rows, values)[0] == winner
            relative = parse_program(json.dumps(contrasts(rows)), count=2)
            assert native.choose([[0]*5] + relative, values)[0] == winner
            inherited_rows = [rows[0]] + [[None if a == b else a for a, b in zip(r, rows[0])]
                                         for r in rows[1:]]
            expanded, _ = parse_inheritance(json.dumps(inherited_rows))
            assert expanded == rows and native.choose(expanded, values)[0] == winner
        print("Model probe self-test: 300 reference, contrast and inheritance programs; zero decision mismatches")
        return
    if not args.model:
        p.error("--model required unless running --self-test")
    totals = {m: {"correct": 0, "valid": 0, "prompt": 0, "completion": 0,
                  "seconds": 0.0, "native_seconds": 0.0, "program_exact": 0,
                  "truncated": 0, "inherited_fields": 0} for m in modes_selected}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.touch(exist_ok=False)
    for i, (q, gold, values, winner) in enumerate(cases(args.cases, args.seed, args.shuffle)):
        modes = list(modes_selected)
        offset = i % len(modes)
        modes = modes[offset:] + modes[:offset]
        for mode in modes:
            text, prompt, generated, seconds, finish = completion(
                args.url, args.model, q + PROMPTS[mode], args.max_tokens)
            t = totals[mode]
            t["prompt"] += prompt
            t["completion"] += generated
            t["seconds"] += seconds
            t["truncated"] += finish == "length"
            answer = None
            program_exact = None
            native_seconds = 0.0
            stats = None
            inherited = 0
            try:
                if mode in ("strata", "contrast", "inherit"):
                    if mode == "inherit":
                        rows, inherited = parse_inheritance(text)
                        t["inherited_fields"] += inherited
                    else:
                        rows = parse_program(text, 2 if mode == "contrast" else 3)
                    program_exact = rows == (contrasts(gold) if mode == "contrast" else gold)
                    t["program_exact"] += program_exact
                    if mode == "contrast":
                        rows = [[0]*5] + rows
                    start = perf_counter()
                    answer, stats = native.choose(rows, values)
                    native_seconds = perf_counter() - start
                    t["native_seconds"] += native_seconds
                else:
                    answer = parse_answer(text, mode)
                t["valid"] += 1
                t["correct"] += answer == winner
            except (ValueError, TypeError):
                pass
            record = {"case": i+1, "mode": mode, "model": args.model,
                      "question": q, "prompt_tokens": prompt, "completion_tokens": generated,
                      "seconds": seconds, "native_seconds": native_seconds,
                      "finish_reason": finish, "answer": answer, "expected": winner,
                      "correct": answer == winner, "program_exact": program_exact, "inherited_fields": inherited,
                      "output": text, "native_stats": (
                          {name: getattr(stats, name) for name, _ in Stats._fields_}
                          if stats is not None else None)}
            if args.output:
                with args.output.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            status = "correct" if answer == winner else "invalid" if answer is None else "wrong"
            print(f"{i+1}/{args.cases} {mode}: {generated} completion tokens; {status}", flush=True)
    for t in totals.values():
        t["total_tokens"] = t["prompt"] + t["completion"]
    print(json.dumps({"cases": args.cases, "seed": args.seed, "shuffled": args.shuffle, "model": args.model, "results": totals}, indent=2))
    print("Token counts from inference backend; controlled cost tasks, not general reasoning. "
          "Compare accuracy and prompt+completion totals, not completion alone.")


if __name__ == "__main__":
    main()
