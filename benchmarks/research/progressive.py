"""Feasibility study, not a packed codec or a production certificate."""
import argparse
from pathlib import Path

import numpy as np


def read_trace(path):
    with path.open("rb") as f:
        d, v = map(int, np.fromfile(f, dtype="<i4", count=2))
        if not (1 <= d <= 2048 and 1 <= v <= 256000):
            raise ValueError("Invalid trace dimensions")
        w = np.fromfile(f, dtype="<f4", count=v * d).reshape(v, d)
        record = np.dtype([
            ("meta", "<i4", (3,)), ("x", "<f4", (d,)),
            ("logits", "<f4", (v,)),
        ])
        if (path.stat().st_size - f.tell()) % record.itemsize:
            raise ValueError("Truncated trace")
        data = np.fromfile(f, dtype=record)
    if not len(data) or not np.isfinite(w).all():
        raise ValueError("Invalid trace")
    x = data["x"].astype(np.float64)
    y = data["logits"].astype(np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite activations or scores")
    if not np.array_equal(y.argmax(axis=1), data["meta"][:, 2]):
        raise ValueError("Invalid reference winners")
    return w, x, y


def encode(w):
    """Simulate an eight-bit prefix and variable-width per-weight tail."""
    v, d = w.shape
    u = w.view(np.uint32)
    exp = (u >> 23) & 255
    hist = np.zeros((v, 256), dtype=np.int32)
    np.add.at(hist, (np.repeat(np.arange(v), d), exp.ravel()), 1)
    hist[:, 0] = 0
    hist[:, 255] = 0
    cum = np.pad(hist.cumsum(axis=1), ((0, 0), (1, 0)))
    # Fifteen consecutive normal exponent codes; code 15 is an escape.
    base = (cum[:, 16:256] - cum[:, 1:241]).argmax(axis=1) + 1
    inside = (exp >= base[:, None]) & (exp < base[:, None] + 15)
    prefix = (
        ((u >> 24) & 128)
        | np.where(inside, (exp - base[:, None]) << 3, 120)
        | np.where(inside, (u >> 20) & 7, 0)
    ).astype(np.uint8)
    tail = np.where(inside, u & ((1 << 20) - 1), u).astype(np.uint32)

    b = prefix.astype(np.uint32)
    ordinary = ((b >> 3) & 15) != 15
    coarse_bits = (
        ((b & 128) << 24)
        | ((base[:, None].astype(np.uint32) + ((b >> 3) & 15)) << 23)
        | ((b & 7) << 20)
    )
    recon = np.where(ordinary, coarse_bits | tail, tail).astype(np.uint32)
    if not np.array_equal(recon, u):
        raise AssertionError("Lossless round trip failed")
    coarse = np.where(ordinary, coarse_bits, 0).astype(np.uint32).view(np.float32)
    tail_bytes = (20 * ordinary.sum(axis=1) + 32 * (~ordinary).sum(axis=1) + 7) // 8
    print(f"Bitwise reconstruction: {v*d:,} weights matched")
    print(f"Escape rate: {(~ordinary).mean():.3%}")
    return coarse, tail_bytes


def experiment(w, x, y):
    v, d = w.shape
    coarse, tail_bytes = encode(w)
    w = w.astype(np.float64)
    coarse = coarse.astype(np.float64)
    residual = w - coarse
    wn = np.linalg.norm(w, axis=1)
    xn = np.linalg.norm(x, axis=1)
    # Allow for reference FP32 accumulation and underflow. The added
    # float64 slack is empirical; this is not an outward-rounded proof.
    fp = 4 * d * np.finfo(np.float32).eps * wn[:, None] * xn[None, :]
    fp += 4 * d * np.finfo(np.float32).tiny
    est = coarse @ x.T
    seed = est.argmax(axis=0)
    reference = y.T
    t = np.arange(len(seed))
    best = reference[seed, t]
    total_bytes = 4 * v * d
    print(f"Shape: {v} x {d}, decisions: {len(x)}")
    print("Group  storage/FP32  mean_rows  p95_rows  max_rows  payload/FP32")
    for g in dict.fromkeys((16, 32, 64, 128, d)):
        if d % g:
            continue
        rn = np.linalg.norm(residual.reshape(v, -1, g), axis=2)
        # Model storage of outward-rounded FP32 norm metadata.
        rn = np.nextafter(rn.astype(np.float32), np.float32(np.inf)).astype(np.float64)
        qn = np.linalg.norm(x.reshape(len(x), -1, g), axis=2)
        err = rn @ qn.T + fp + 1e-10 * (wn[:, None] * xn[None, :] + 1)
        if np.any(np.abs(est - reference) > err):
            raise AssertionError(f"Interval violation at group size {g}")
        keep = est + err >= best
        selected = np.argmax(np.where(keep, reference, -np.inf), axis=0)
        if not np.array_equal(selected, reference.argmax(axis=0)):
            raise AssertionError(f"Token mismatch at group size {g}")
        rows = keep.sum(axis=0)
        # Eight-bit prefix, row-aligned tails, one base byte and an
        # eight-byte offset per row, four bytes per residual norm.
        # Excludes allocator overhead, scratch, extra final offset.
        prefix_and_meta = v*d + v*9 + v*(d//g)*4
        storage = prefix_and_meta + tail_bytes.sum()
        traffic = prefix_and_meta + (tail_bytes[:, None] * keep).sum(axis=0)
        print(f"{g:5d} {storage/total_bytes:13.3f} {rows.mean():10.1f} "
              f"{np.percentile(rows,95):9.0f} {rows.max():9d} "
              f"{traffic.mean()/total_bytes:13.3f}")
    print("All simulated intervals and selected reference tokens matched.")
    print("Payload estimates only; no packed storage or timing was measured.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    experiment(*read_trace(args.trace))
