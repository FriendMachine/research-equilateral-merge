"""Export the nine-range proof for the standard-library replay.

The generator can use SciPy. No code here is trusted by sign_replay.py.
Format: gzip-compressed JSON lines in preorder, one file per tree.
A split is [side, probe, pivot]. A leaf is [3, left, right, pair].
Side certificates are omitted on repeated visits with the same split history.
Never use threads for this exporter: each process records its own LP calls.
"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from . import (
        sign_oracle as so,
    )
    from . import (
        sign_pairs as sp,
    )
    from . import (
        sign_regions as sr,
    )
    from . import (
        sign_tiny as st,
    )
else:
    import sign_oracle as so
    import sign_pairs as sp
    import sign_regions as sr
    import sign_tiny as st

D = so.D


class Record:
    """Record nonzero row multipliers as pairs of indices and integers."""

    def __init__(self):
        self.calls = []

    def __enter__(self):
        self.saved = so.integer_proof
        so.integer_proof = self.track
        return self.calls

    def __exit__(self, *args):
        so.integer_proof = self.saved

    def track(self, H, G, weights):
        ix = np.flatnonzero((weights > 0) & (weights <= 9000))
        c = np.rint(so.W * weights[ix]).astype(np.int64)
        sparse = np.column_stack((ix[c > 0], c[c > 0])).reshape(-1).tolist()
        self.calls.append([int(not H.any()), *sparse])
        return so.bound(H, G[ix], c)


@lru_cache(maxsize=512)
def block(band, path):
    unit = sr.O // D
    init = sr.initial(band) if band else st.starting()
    probe = sr.PROBES if band else st.probes
    rows = np.vstack([init] + [sign * (probe[i] - n * unit) for i, n, sign in path])
    with Record() as calls:
        b = sr.Box(band, rows) if band else st.Small(rows)
    if calls[-1][0]:
        assert not b.ok
        proof = [1, calls[-1][1:]]
    else:
        assert len(calls) == 2 * len(probe)
        proof = [0, *[c[1:] for c in calls]]
    return b, proof


def cuts(a, b, pt, tiny):
    # Dynamic products are described by two indices into the lists of
    # nonnegative factors. Chord and log rows carry their parameters.
    values = []
    tags = []
    slack = (a.E @ sp.moments(pt) @ b.E.T) / (D * D)
    ia, ib = np.where(slack < -0.000001)
    if len(ia):
        sel = np.argsort(slack[ia, ib])[:36]
        l, r = ia[sel], ib[sel]
        values.extend(so.relax(sp.prod(a.E[l], b.E[r]), D))
        tags.extend([0, int(i), int(j)] for i, j in zip(l, r, strict=True))
    specs = []
    rows = list(st.compare(a, b, pt, specs)) if tiny else sp.chords(a, b, pt, specs)
    for row, tag in zip(rows, specs, strict=True):
        if row @ pt < -1:
            values.append(row)
            tags.append(tag)
    for side, (loc, mat) in enumerate(((sp.IX, sp.LHS), (sp.IY, sp.RHS))):
        x = pt[loc]
        if tiny and not side:
            u, v = (2 / 3) * (1 - x[2]), (2 / 3) * (1 + x[2])
            m = max(1, min(1024, round(float(64 * u / max(1e-5, v)))))
            n = max(
                1, min(1024, round(float(64 * (x[4] - u) / max(1e-5, 2 * v - x[4]))))
            )
            line = st.log0(m, n)
            if line @ x < -1:
                values.append(line @ mat)
                tags.append([3, 0, 0, m, n])
        else:
            specs = []
            rows = sr.more_logs(x, specs)
            for row, tag in zip(rows, specs, strict=True):
                values.append(row @ mat)
                tags.append([3, side, *tag])
    return values, tags


def solve(a, b, lo, hi, tiny):
    rows = st.base(a, b) if tiny else sp.base(a, b, lo, hi)
    lp = so.Oracle(rows)
    tags = []
    with Record() as calls:
        for _ in range(11):
            ub, pt = lp.trial(D * sp.Z, strict=False)
            if ub is None or ub <= 0:
                dual = calls[-1]
                for i in range(1, len(dual), 2):
                    if dual[i] >= len(rows):
                        dual[i] = tags[dual[i] - len(rows)]
                return None, dual
            nxt, ids = cuts(a, b, pt, tiny)
            if not nxt:
                break
            assert len(nxt) == len(ids)
            tags.extend(ids)
            lp.add(np.array(nxt))
    return pt, None


def generate(dest, code):
    so.check_mode()
    begin = perf_counter()
    path = dest / (code + ".jsonl.gz")
    upper = code.endswith("h")
    i, j = map(int, code.removesuffix("h"))
    assert 0 <= i <= j <= 8 and j > 0 and (i or not upper)
    end = (4 * sr.EDGES[j + 1] - sr.EDGES[i]) // 3 + 1
    mid = 3 * D // 4
    root = (mid, end) if upper else (0, min(end, mid))
    assert root[0] < root[1]
    seen = set()
    total = leaves = deep = 0

    def emit(obj):
        out.write(json.dumps(obj, separators=(",", ":")).encode() + b"\n")

    def one(band, path, pr):
        key = (band, path)
        if key in seen:
            return None
        seen.add(key)
        return pr

    def visit(x, y, lo, hi, d):
        nonlocal total, leaves, deep
        assert d <= 60
        total += 1
        deep = max(deep, d)
        if total % 5000 == 0:
            print(code, total, len(seen), round(perf_counter() - begin, 2), flush=True)
        a, pa = block(i, x)
        b, pb = block(j, y)
        pt, cert = solve(a, b, lo, hi, i == 0) if a.ok and b.ok else (None, None)
        if pt is None:
            leaves += 1
            emit([3, one(i, x, pa), one(j, y, pb), cert])
            return
        if i:
            side, index, pivot = sp.choice(a, b, lo, lo if upper else hi, pt)
        else:
            (_, index, pivot), side = st.choice(a, b, pt)
        emit([side, index, pivot])
        if side == 2:
            assert lo < pivot < hi and i > 0
            visit(x, y, pivot, hi, d + 1)
            visit(x, y, lo, pivot, d + 1)
        else:
            assert side in (0, 1)
            h = (a, b)[side]
            assert h.lo[index] < pivot < h.hi[index]
            for sign in (-1, 1):
                plus = ((index, pivot, sign),)
                visit(x if side else x + plus, y + plus if side else y, lo, hi, d + 1)

    with (
        path.open("xb") as file,
        gzip.GzipFile(
            filename="", mode="wb", compresslevel=3, fileobj=file, mtime=0
        ) as out,
    ):
        visit((), (), *root, 0)
    assert total == 2 * leaves - 1
    print(
        "WROTE",
        code,
        total,
        leaves,
        deep,
        len(seen),
        path.stat().st_size,
        round(perf_counter() - begin, 2),
        flush=True,
    )
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("codes", nargs="*")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    codes = [f"{i}{j}" for i in range(9) for j in range(max(1, i), 9)]
    codes.extend(["17h", "18h", "28h", "38h", "48h"])
    if args.codes:
        assert set(args.codes) <= set(codes)
        codes = args.codes
    if args.workers == 1:
        n = sum(generate(args.directory, c) for c in codes)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(generate, args.directory, c) for c in codes]
            n = sum(job.result() for job in jobs)
    print("Wrote", len(codes), "trees,", n, "nodes")


if __name__ == "__main__":
    main()
