"""Post-hoc format-only replay of the first hosted pilot; no new generation."""
import argparse
import collections
import json
from pathlib import Path
import zipfile

from model_probe import Native, cases, contrasts, parse_answer, parse_program


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--library", type=Path, default=Path("build/libstrata-necessity.so"))
    args = p.parse_args()
    native = Native(args.library)
    with zipfile.ZipFile(args.archive) as z:
        records = [json.loads(line) for line in z.read("requests.jsonl").splitlines()]
        environment = json.loads(z.read("environment.json"))
    reference = list(cases(environment["cases"]))
    seen = set()
    totals = collections.defaultdict(collections.Counter)
    for r in records:
        i, mode = r["case"], r["mode"]
        if not 1 <= i <= len(reference) or mode not in ("direct", "text", "strata", "contrast"):
            raise ValueError("Unexpected case or mode")
        if (i, mode) in seen:
            raise ValueError("Duplicate record")
        seen.add((i, mode))
        q, gold, values, winner = reference[i-1]
        if q != r["question"] or winner != r["expected"]:
            raise ValueError("Archive and benchmark corpus disagree")
        t = totals[mode]
        t["cases"] += 1
        t["strict_correct"] += r["correct"]
        t["strict_valid"] += r["answer"] is not None
        t["prompt"] += r["prompt_tokens"]
        t["completion"] += r["completion_tokens"]
        try:
            if mode in ("strata", "contrast"):
                rows = parse_program(r["output"], 3 if mode == "strata" else 2)
                t["exact_program"] += rows == (gold if mode == "strata" else contrasts(gold))
                answer, _ = native.choose(rows if mode == "strata" else [[0]*5] + rows, values)
            else:
                answer = parse_answer(r["output"], mode)
        except (ValueError, TypeError):
            continue
        t["normalized_valid"] += 1
        t["normalized_correct"] += answer == winner
    if len(seen) != len(reference)*4:
        raise ValueError("Missing pilot records")
    print(json.dumps({mode: dict(t) for mode, t in totals.items()}, indent=2))
    print("Post-hoc normalization, not fresh model evidence. No coefficients or answers repaired.")


if __name__ == "__main__":
    main()
