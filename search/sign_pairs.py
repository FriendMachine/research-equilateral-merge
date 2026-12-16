"""Check one or more pairs of noninitial price ranges with integer certificates.

Usage from explore, with assertions enabled and single-threaded BLAS:
uv run --offline --no-sync python -B six_glue/sign_pairs.py 13 47
"""

import argparse
from math import isqrt
from time import perf_counter

import numpy as np

if __package__:
    from .sign_oracle import D, Oracle, check_mode, relax
    from .sign_regions import (
        CAP,
        DEN,
        DIFF,
        EDGES,
        PRICE,
        PROBES,
        SKEW,
        X0,
        A,
        B,
        Box,
        G,
        J,
        M,
        O,
        P,
        S,
        U,
        X,
        more_logs,
    )
    from .sign_schedule import price_line
else:
    from sign_oracle import D, Oracle, check_mode, relax
    from sign_regions import (
        CAP,
        DEN,
        DIFF,
        EDGES,
        PRICE,
        PROBES,
        SKEW,
        X0,
        A,
        B,
        Box,
        G,
        J,
        M,
        O,
        P,
        S,
        U,
        X,
        more_logs,
    )
    from sign_schedule import price_line
check_mode()

# Pair coordinates, two eight-vectors, their 4x4 products, t, J, a
# positive shortfall z (which may be capped at 1), and a constant.

EYE = np.eye(36, dtype=np.int64)
IX = [*range(8), 35]
IY = [*range(8, 16), 35]
LHS, RHS = EYE[IX], EYE[IY]
T, H, Z, E = EYE[-4:]
CUBE = np.array([[i >> k & 1 for k in range(3)] for i in range(8)], dtype=np.int64)


def prod(a, b):
    """Product of two affine forms, without rescaling. Returns scale D^2."""
    if a.shape[-1] == 9:
        assert not a[..., 4:8].any() and not b[..., 4:8].any()
        a, b = a[..., PRICE], b[..., PRICE]
    assert a.shape[-1] == b.shape[-1] == 5 and a.dtype == b.dtype == np.int64
    assert max(a.max(), b.max()) <= 4 * D and min(a.min(), b.min()) >= -4 * D
    c = np.einsum("...i,...j->...ij", a, b).reshape(-1, 5, 5)
    out = np.zeros((len(c), 36), dtype=np.int64)
    out[:, :4] = c[:, :4, 4]
    out[:, 8:12] = c[:, 4, :4]
    out[:, 16:32] = c[:, :4, :4].reshape(-1, 16)
    out[:, -1] = c[:, 4, 4]
    return out[0] if a.ndim == b.ndim == 1 else out


def exact(v):
    assert not (v % D).any()
    return v // D


RAW = D * (T - E) + exact(prod(P, P).sum(axis=0) + 2 * prod(M, M).sum(axis=0))
DIRECT = np.stack(
    [
        exact(prod(A, O - B).sum(axis=0)) + G @ (LHS - RHS) - D * T,
        exact(prod(O - B, A).sum(axis=0)) + G @ (RHS - LHS) - D * T,
    ]
)


def j_limits(a, b):
    def rng(x):
        lo = np.minimum(CAP, np.minimum(x.lo[:3], D - x.hi[:3]))
        hi = np.minimum(CAP, np.minimum(x.hi[:3], D - x.lo[:3]))
        assert (lo >= 0).all() and (lo <= hi).all()
        return lo, hi

    l, h = rng(a)
    u, v = rng(b)
    return int(l @ u) // (3 * D), -(-2 * int(h @ v) // (3 * D))


def sign_rows(a, b):
    # min(0,uu')=(uu'-|u||u'|)/2. The lower bound on each summand
    # may instead use rr'>=-ww'. Each of the eight sums works.
    ww = prod(a.W, b.W)
    uu = prod(SKEW, SKEW)
    absuv = prod(a.U, b.U)
    lower = 4 * ww.sum(axis=0) + CUBE @ (2 * ww + uu - absuv)
    rows = [relax(12 * D * D * H - lower, 12 * D)]
    # Use a common majorant for all three w's on each side.
    choices = [np.broadcast_to(CAP * (O // D), (3, 9)), DEN, O - DEN]
    combos = np.stack([prod(l, r).sum(axis=0) for l in choices for r in choices])
    upper = np.vstack((8 * combos, 6 * combos + (uu + absuv).sum(axis=0)))
    rows.append(relax(upper - 12 * D * D * H, 12 * D))
    return np.vstack(rows)


def lever(a, b, t0, t1):
    lo, hi = j_limits(a, b)
    alpha, beta = price_line(a.i, b.i)
    assert 0 <= lo <= hi <= D and -3 * D <= alpha <= D and 0 <= beta <= 5 * D
    assert 0 <= t0 <= t1 <= D and type(t0) is type(t1) is int
    # Lower planes of (alpha+beta*t)J using t at either endpoint.
    # Round down each product coefficient before forming the plane.
    # The remaining constants are computed with Python integers.
    rows = [H * D - lo * E, hi * E - H * D]
    z = RAW - D * Z
    rows.append(z + D * H)
    for val, j in ((t0, lo), (t1, hi)):
        k = alpha + (beta * val) // D
        slope = (beta * j) // D
        const = -((-beta * j * val) // (D * D))
        rows.append(z - k * H - slope * T + const * E)
    return np.stack(rows)


def essentials(a, b):
    ix = [1, 4, 11, 12]

    def main(box):
        m = PROBES[ix]
        return np.vstack(
            (m - box.lo[ix, None] * (O // D), box.hi[ix, None] * (O // D) - m)
        )

    return relax(prod(main(a)[:, None], main(b)[None]), D)


def harmonic(a, b):
    # Each secant in s or s' is below the harmonic mean. Interpolate four
    # downward-rounded corner values. The only nonzero coefficients are
    # constant, s, s' and ss', all multiplying nonnegative variables.
    l, h = map(int, a.lim[1])
    u, v = map(int, b.lim[1])
    assert 0 <= l <= h <= D and 0 <= u <= v <= D
    h = max(h, l + D // 1000)
    v = max(v, u + D // 1000)

    def val(x, y):
        return x * y // max(1, x + y)

    q = val(l, u)
    dx = val(h, u) - q
    dy = val(l, v) - q
    dxy = val(h, v) - q - dx - dy
    den = (h - l) * (v - u)
    const = q * den - l * dx * (v - u) - u * dy * (h - l) + dxy * l * u
    c0 = const // den
    c1 = D * (dx * (v - u) - dxy * u) // den
    c2 = D * (dy * (h - l) - dxy * l) // den
    c3 = D * D * dxy // den
    assert max(map(abs, (c0, c1, c2, c3))) <= 4 * D
    ss = exact(prod(S, S))
    ch = c0 * E + c1 * (S // D) @ LHS + c2 * (S // D) @ RHS + c3 * (ss // D)
    m = max(0, D - max(h, v))
    z = 2 * S @ (LHS + RHS) - 2 * D * T - ch - m * ((S - X0) // D) @ (LHS + RHS)
    w = (2 * O - X[1] - X[2] - S) // D
    wa = (2 * D - h) * u // (2 * (h + u))
    wb = (2 * D - v) * l // (2 * (v + l))
    C = 2 * z - ss - 2 * (wa * w @ LHS + wb * w @ RHS)
    skew = exact(prod(S, U) + prod(U, S))
    return np.vstack(
        (C, relax(np.stack(((h + v) * z - D * skew, (h + v) * z + D * skew)), D))
    )


def base(a, b, t0, t1):
    assert a.i <= b.i
    # The pair is ordered by increasing B0, also within a range.
    return np.vstack(
        [
            a.rows @ LHS,
            b.rows @ RHS,
            DIRECT,
            D * T - t0 * E,
            t1 * E - D * T,
            B[0] @ (RHS - LHS),
            4 * B[0] @ RHS - B[0] @ LHS - 3 * D * T,
            X @ (LHS + RHS) - D * T,
            D * T - X @ (LHS - RHS),
            D * T - X @ (RHS - LHS),
            sign_rows(a, b),
            lever(a, b, t0, t1),
            essentials(a, b),
            harmonic(a, b),
        ]
    )


def chords(a, b, pt, tags=None):
    # The suggested fractions and hyperbolic parameters may be arbitrary.
    xx = X @ pt[IX] / D
    yy = X @ pt[IY] / D
    u = (1 + xx**2 - xx[J] ** 2) / 2
    v = (1 + yy**2 - yy[J] ** 2) / 2
    h = np.sqrt(np.maximum(0.0000001, xx**2 - u**2))
    k = np.sqrt(np.maximum(0.0000001, yy**2 - v**2))
    fraction = np.clip((u * k + v * h) / (h + k), 0.0, 1.0)
    sides = []
    for i in range(3):
        m = round(float(fraction[i]) * D)
        assert type(m) is int and 0 <= m <= D
        r = isqrt(m * (D - m))
        y = exact((D - m) * X[i] + m * X[J[i]])

        tag = [1, i, m]

        def side(box, idx, i=i, y=y, r=r, m=m, tag=tag):
            sec = box.C[i]
            w = y @ pt[idx] / D
            z = r * (sec @ pt[idx]) / (D * D)
            proposal = z / np.sqrt(max(0.000001, w * w - z * z))
            beta = min(64 * D, max(0, round(D * float(proposal))))
            tag.append(beta)
            alpha = isqrt(D * D + beta * beta) + 1
            assert type(beta) is int and 0 <= beta <= 64 * D
            assert alpha * alpha - beta * beta >= D * D
            # sec >= 0 on the allowed interval, so round subtracted
            # factor down. Truncate useless near-vertical suggestions.
            sub = beta * r // D
            if abs(sec).max() > 120 * D:
                return X[i] + m * (O // D)
            return relax(alpha * y - sub * sec, D)

        sides.append(side(a, IX) @ LHS + side(b, IY) @ RHS - D * T)
        if tags is not None:
            tags.append(tag)
    return np.stack(sides)


def moments(pt):
    c = np.ones((5, 5))
    c[:4, :4] = pt[16:32].reshape((4, 4))
    c[:4, 4] = pt[:4]
    c[4, :4] = pt[8:12]
    return c


def certify(a, b, t0, t1, steps=11):
    init = base(a, b, t0, t1)
    solver = Oracle(init)
    for it in range(steps):
        value, pt = solver.trial(D * Z, strict=False)
        if value is None or value <= 0:
            return None, it + 1
        slack = (a.E @ moments(pt) @ b.E.T) / (D * D)
        ia, ib = np.where(slack < -0.000001)
        more = []
        if len(ia):
            keep = np.argsort(slack[ia, ib])[:36]
            more.extend(relax(prod(a.E[ia[keep]], b.E[ib[keep]]), D))
        h = chords(a, b, pt)
        more.extend(h[h @ pt < -1.0])
        for idx, mat in ((IX, LHS), (IY, RHS)):
            rows = more_logs(pt[idx])
            if rows:
                more.extend(np.array(rows) @ mat)
        if not more:
            break
        solver.add(np.array(more))
    return pt, it + 1


def choice(a, b, t0, t1, pt):
    # Only controls search order. Every split covers its parent.
    w, y = pt[IX], pt[IY]
    cov = moments(pt)[:4, :4] - np.outer(w[:4], y[:4])
    t, j = pt[-4:-2]
    alpha, beta = (x / D for x in price_line(a.i, b.i))
    kt = alpha + beta * t
    lo, hi = (x / D for x in j_limits(a, b))
    tilt = max(
        0.0,
        min(
            beta * (t - t0 / D) * (j - lo),
            beta * (t1 / D - t) * (hi - j),
            j * (kt + 1.0),
        ),
    )
    c = CAP / D

    def parts(x):
        u = SKEW @ x / D
        s = DEN @ x / D
        return np.minimum(c, np.minimum(s, 1.0 - s)), u

    lw, lu = parts(w)
    rw, ru = parts(y)
    su = (lu * ru).clip(-lw * rw, lw * rw)
    val = (
        lw @ rw / 2
        + np.where(kt >= 0, np.minimum(0.0, su), np.maximum(0.0, su)).sum() / 6
    )
    short = max(0.0, (val - j) * kt)

    def gap(x):
        radii = X @ x / D
        h = (1.0 + radii**2 - radii[J] ** 2) / 2
        return h, np.sqrt(np.maximum(0.0, radii**2 - h**2))

    h, k = gap(w)
    u, v = gap(y)
    chord = np.sqrt((h - u) ** 2 + (k + v) ** 2)

    def deficit(box, p):
        return np.sqrt(np.maximum(0.0, 1.0 - (DIFF @ p / D) ** 2)) - box.C @ p / D

    total = np.maximum(0.0001, deficit(a, w) + deficit(b, y))

    def mx(box, r, gcv):
        width = (box.hi - box.lo) / D
        cen = PROBES @ r / D
        bounds = np.sqrt(np.maximum(0.0, (cen - box.lo / D) * (box.hi / D - cen)))
        base = bounds * 0.001 + 0.0005 * width
        base[9:13] += (
            np.maximum(0.0, np.array([0.8, 0.55, 2.1, 1.1]) * np.diag(gcv))
            + np.linalg.norm(gcv, axis=1) * 0.20
        )
        base[6:9] += np.maximum(0.0, t - chord) * deficit(box, r) / total
        l = np.maximum(
            0.0, np.minimum(c, np.minimum(cen[:3], 1 - cen[:3])) - box.W @ r / D
        )
        m = np.maximum(0.0, box.U @ r / D - np.abs(cen[3:6]))
        base[:3] += short * l / max(0.001, l.sum() + m.sum() / 4)
        base[3:6] += short * m / max(0.001, l.sum() * 4 + m.sum())
        base[box.hi - box.lo < 2] = -1.0
        ix = int(np.argmax(base))
        low, high = map(int, box.lim[ix])
        p = (low + high) // 2
        if (
            ix in (3, 4, 5, 10, 11, 12)
            and low < -0.20 * (high - low)
            and high > 0.20 * (high - low)
        ):
            p = 0
        return float(base[ix]), ix, p

    best = [mx(a, w, cov), mx(b, y, cov.T)]
    if t1 - t0 >= 2:
        p = max(
            t0 + 1,
            min(
                t1 - 1,
                round(min(t1 - 0.25 * (t1 - t0), max(t0 + 0.3 * (t1 - t0), D * t))),
            ),
        )
        best.append((0.7 * tilt, 0, p))
    k = max(range(len(best)), key=lambda i: best[i][0])
    return k, best[k][1], best[k][2]


def tree(i, j, limit=0, depth=64, report=1000):
    assert 1 <= i <= j <= 8
    start = perf_counter()
    todo = [
        (Box(i), Box(j), 0, min(3 * D // 4, (4 * EDGES[j + 1] - EDGES[i]) // 3 + 1), 0)
    ]
    count = leaves = rounds = deep = 0
    portion = 0.0
    while todo:
        a, b, t0, t1, d = todo.pop()
        count += 1
        deep = max(deep, d)
        if count % report == 0:
            print(
                i,
                j,
                "nodes",
                count,
                "time",
                round(perf_counter() - start, 2),
                "depth",
                deep,
                "iters",
                round(rounds / count, 1),
                "position",
                round(portion, 7),
                flush=True,
            )
        if not a.ok or not b.ok:
            leaves += 1
            portion += 2.0 ** (-d)
            continue
        pt, iters = certify(a, b, t0, t1)
        rounds += iters
        if pt is None:
            leaves += 1
            portion += 2.0 ** (-d)
            continue
        if d >= depth or (limit and count >= limit):
            print(
                "open",
                i,
                j,
                "nodes",
                count,
                "depth",
                d,
                pt[:16].round(7),
                pt[-4:],
                t0,
                t1,
                flush=True,
            )
            return None
        side, u, pivot = choice(a, b, t0, t1, pt)
        if side == 2:
            assert type(pivot) is int and t0 < pivot < t1
            todo.extend([(a, b, t0, pivot, d + 1), (a, b, pivot, t1, d + 1)])
        else:
            for h in (a, b)[side].split(u, pivot):
                todo.append((a, h, t0, t1, d + 1) if side else (h, b, t0, t1, d + 1))
    assert 2 * leaves - count == 1
    print(
        "PASS",
        i,
        j,
        "nodes",
        count,
        "leaves",
        leaves,
        "depth",
        deep,
        "time",
        round(perf_counter() - start, 2),
        flush=True,
    )
    return count, leaves, deep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", nargs="+")
    parser.add_argument("--depth", type=int, default=60)
    parser.add_argument("--report", type=int, default=5000)
    args = parser.parse_args()
    n = 0
    for code in args.pairs:
        i, j = map(int, code)
        result = tree(i, j, report=args.report, depth=args.depth)
        if result is None:
            raise ArithmeticError(f"Failed pair {code}")
        n += result[0]
    print("Verified", len(args.pairs), "range pairs in", n, "nodes", flush=True)


if __name__ == "__main__":
    main()
