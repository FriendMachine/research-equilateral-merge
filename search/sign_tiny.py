"""Price range 0 against any other range, with no lower cutoff on s.

In the first row the variables of sign_regions mean
    unused, U, F, V, X, L1, L2, G, 1.
Divide by s, so U=(p1-p2)/s and X=x0/s, Lj=(1-xj)/s.
Write the second row in the ordinary unscaled coordinates.
The pair variables T,H are (t-y0)/s and J/s respectively.
"""

import argparse
from fractions import Fraction as Q
from functools import cache
from math import isqrt
from time import perf_counter

import numpy as np

if __package__:
    from . import sign_pairs as sp
    from . import sign_regions as sr
    from .sign_oracle import D, Oracle, check_mode, relax
    from .sign_schedule import price_line
else:
    import sign_pairs as sp
    import sign_regions as sr
    from sign_oracle import D, Oracle, check_mode, relax
    from sign_schedule import price_line

check_mode()

O, S, U, F, V, X, G = sr.O, sr.S, sr.U, sr.F, sr.V, sr.X, sr.G
E, T, H, Z = sp.E, sp.T, sp.H, sp.Z
L, R = sp.LHS, sp.RHS
IX, IY = sp.IX, sp.IY
unit = O // D
den = sr.DEN - S + O
skew = sr.SKEW
probes = np.vstack((den, skew, X, X[1] + X[2], U, F, V, U - V, U + V, F - V, F + V))


def translate(rows):
    # Keep a row c+a.s at the degenerate tip only if c is exactly
    # zero after all previous rounding. Divide by s>0.
    assert rows.ndim == 2 and rows.shape[1] == 9
    select = rows[rows[:, 5] + rows[:, 6] + rows[:, 8] == 0].copy()
    select[:, 8] = select[:, 0]
    select[:, 0] = 0
    select[:, 5:7] *= -1
    return select


@cache
def log0(m, n):
    # Tau=0, i=0. Apply the upper rounding to the rescaled
    # coefficients including the constant (1-F or 1+F).
    a, b, c, u, gain = sr.log_terms(0, 1, 2, Q(0))
    q, r = Q(m, 64), Q(n, 64)
    assert q > 0 and r > 0
    vec = q * b - (1 + sr.lower_log(q)) * a + r * u - (1 + sr.lower_log(r)) * c + gain
    assert all(not vec[i] for i in (5, 6, 8))
    vec[8] = vec[0]
    vec[0] = 0
    return sr.upper(vec)


@cache
def starting():
    return np.vstack(
        (
            translate(sr.initial(0)),
            translate(sr.p_init(0)),
            den + skew,
            den - skew,
            O - 3 * F,
            O + 3 * F,
            2 * X[0] - O,
            O - X[0],
            [
                log0(m, n)
                for m, n in [
                    (37, 20),
                    (52, 32),
                    (59, 47),
                    (64, 64),
                    (70, 84),
                    (79, 108),
                    (90, 170),
                ]
            ],
        )
    )


class Small:
    def __init__(self, rows=None):
        self.rows = starting() if rows is None else rows
        self.ok = False
        solver = Oracle(self.rows)
        lim = []
        for probe in probes:
            lo, _ = solver.trial(-probe)
            if lo is None:
                return
            hi, _ = solver.trial(probe)
            if hi is None:
                return
            lim.append((-lo, hi))
        self.lim = np.array(lim, dtype=np.int64)
        self.lo, self.hi = self.lim.T
        self.lo[6:9] = np.maximum(self.lo[6:9], 0)
        self.hi[6:9] = np.minimum(self.hi[6:9], D)
        self.lo[11] = max(self.lo[11], -D // 3)
        self.hi[11] = min(self.hi[11], D // 3)
        self.lo[:] = np.maximum(self.lo, -2 * D)
        self.hi[:] = np.minimum(self.hi, 2 * D)
        if (self.lo > self.hi).any():
            return
        self.ok = True
        extra = np.vstack(
            (probes - self.lo[:, None] * unit, self.hi[:, None] * unit - probes)
        )
        linear = np.vstack((self.rows, extra))
        keep = (np.abs(linear).max(axis=1) <= 4 * D) & (~np.any(linear[:, 4:8], axis=1))
        self.E = np.unique(linear[keep][:, sr.PRICE], axis=0)
        self.U = sr.secants(skew, self.lim[3:6], "u")
        self.rate = 14 * (D + int(self.lo[11])) // D
        assert 9 <= self.rate <= 18

    def split(self, index, pivot):
        assert type(pivot) is int and self.lo[index] < pivot < self.hi[index]
        eq = probes[index] - pivot * unit
        for v in (eq, -eq):
            yield Small(np.vstack((self.rows, v)))


def sign_rows(a, b):
    ww = sp.prod(den, b.W)
    uv = sp.prod(skew, skew)
    absolute = sp.prod(a.U, b.U)
    low = 4 * ww.sum(axis=0) + sp.CUBE @ (2 * ww + uv - absolute)
    return relax(12 * D * D * H - low, 12 * D)


def principal(a, b):
    def main(box, rows):
        v = [10, 11, 12]
        y = rows[v]
        return np.vstack((y - box.lo[v, None] * unit, box.hi[v, None] * unit - y))

    return relax(sp.prod(main(a, probes)[:, None], main(b, sr.PROBES)[None]), D)


def mul(x, y):
    return sp.exact(sp.prod(x, y))


C = -D * E + 3 * (S @ R) // 2 + mul(U, U) // 2 + 3 * mul(F, F) + mul(V, V)
ETA = (9 * mul(F, F) + 3 * mul(V, V)) // 2
DELTA = (G - F) @ L + 3 * (mul(F, S) - F @ R) // 2 - (mul(V, U) - mul(U, V)) // 2
assert D % 2 == 0


def base(a, b):
    alpha, beta = price_line(0, b.i)
    assert beta == 0 and 0 < alpha <= D
    loss = alpha * H + D * Z
    triangle = C + D * T - a.rate * ((S - X[0]) @ R) - loss
    direct = ETA - loss
    tilt = DELTA - a.rate * ((G - F) @ R)
    return np.vstack(
        (
            a.rows @ L,
            b.rows @ R,
            X[0] @ L - D * T,
            triangle,
            direct,
            triangle + direct + tilt,
            triangle + direct - tilt,
            sign_rows(a, b),
            principal(a, b),
        )
    )


def chord(a, b, i, m, lam, beta):
    assert i in (1, 2)
    assert type(m) is type(lam) is type(beta) is int
    assert 0 <= m <= D and 0 < lam <= 32 * D and 0 <= beta <= 64 * D
    # a.rate >=9 is a lower bound on 1/s. Use fraction
    # zeta*s on side 0-i, where zeta=a.rate*m/D.
    l, h = map(int, a.lim[6])
    assert 0 <= l <= h <= D
    z = a.rate * m
    nums = (l + h) * X[0] - 2 * z * X[i] + (z * z + lam * lam - l * h) * unit
    first = relax(nums, 2 * lam)
    sec = b.C[0 if i == 1 else 2]
    if abs(sec).max() > 120 * D:
        second = X[0] + m * unit
    else:
        y = sp.exact((D - m) * X[0] + m * X[i])
        alpha = isqrt(D * D + beta * beta) + 1
        sub = beta * isqrt(m * (D - m)) // D
        assert alpha * alpha - beta * beta >= D * D
        second = relax(alpha * y - sub * sec, D)
    return first @ L + a.rate * ((second - X[0]) @ R) - D * T


def compare(a, b, pt, tags=None):
    y = pt[IY]
    x = pt[4]
    for i in (1, 2):
        j = 0 if i == 1 else 2
        u = pt[4 + i]
        v = (1 + y[4] ** 2 - y[4 + i] ** 2) * a.rate / 2
        height = np.sqrt(max(0.000001, x * x - u * u))
        other = np.sqrt(max(0.000001, (a.rate * y[4]) ** 2 - v * v))
        f = max(0.0, min(1.0, (u * other + v * height) / (height + other) / a.rate))
        m = round(float(f) * D)
        z = a.rate * m / D
        sec = b.C[j] @ y / D
        sub = sec * np.sqrt(f * (1 - f))
        raw = (1.0 - f) * y[4] + f * y[4 + i]
        beta = min(
            64 * D,
            max(0, round(float(D * sub / np.sqrt(max(0.000001, raw**2 - sub**2))))),
        )
        l, h = a.lim[6] / D
        s = (l + h) * x - l * h - 2 * z * u + z * z
        lam = min(32 * D, max(D // 1000, round(float(D * np.sqrt(max(0.000001, s))))))
        if tags is not None:
            tags.append([2, i, m, lam, beta])
        yield chord(a, b, i, m, lam, beta)


def certify(a, b, steps=11):
    solver = Oracle(base(a, b))
    for it in range(steps):
        result, pt = solver.trial(D * Z, strict=False)
        if result is None or result <= 0:
            return None, it + 1
        more = []
        slack = (a.E @ sp.moments(pt) @ b.E.T) / (D * D)
        ia, ib = np.where(slack < -0.000001)
        if len(ia):
            keep = np.argsort(slack[ia, ib])[:36]
            more.extend(relax(sp.prod(a.E[ia[keep]], b.E[ib[keep]]), D))
        for line in compare(a, b, pt):
            if line @ pt < -1.0:
                more.append(line)
        x, y = pt[IX], pt[IY]
        u, v = (2.0 / 3) * (1 - x[2]), (2.0 / 3) * (1 + x[2])
        m = max(1, min(1024, round(float(64 * u / max(0.00001, v)))))
        n = max(
            1, min(1024, round(float(64 * (x[4] - u) / max(0.00001, 2 * v - x[4]))))
        )
        line = log0(m, n)
        if line @ x < -1.0:
            more.append(line @ L)
        rows = sr.more_logs(y)
        if rows:
            more.extend(np.array(rows) @ R)
        if not more:
            break
        solver.add(np.array(more))
    return pt, it + 1


def choice(a, b, pt):
    x, y = pt[IX], pt[IY]
    cov = sp.moments(pt)[1:4, :4] - np.outer(x[1:4], y[:4])
    cv = abs(cov)
    va, vb = (probes @ x) / D, (sr.PROBES @ y) / D
    la, lb = 0.001 * (a.hi - a.lo) / D, 0.001 * (b.hi - b.lo) / D
    la[10:13] += 0.2 * cv.sum(axis=1) + np.diag(cv[:, 1:]) * [0.5, 2.0, 1.0]
    lb[9:13] += 0.2 * cv.sum(axis=0)
    lb[10:13] += np.diag(cv[:, 1:]) * [0.5, 2.0, 1.0]
    la[11] += 0.015 * (x[2] - a.lo[11] / D)
    skew1 = va[3:6]
    skew2 = vb[3:6]
    missing = np.maximum(
        0.0, np.minimum(0.32, np.minimum(vb[:3], 1.0 - vb[:3])) - b.W @ y / D
    )
    k = price_line(0, b.i)[0] / D
    lb[:3] += 0.5 * k * missing * va[:3]
    la[3:6] += k * (a.U @ x / D - abs(skew1)) * (b.U @ y / D) / 12
    lb[3:6] += k * (b.U @ y / D - abs(skew2)) * (a.U @ x / D) / 12
    t = pt[-4]
    l, h = a.lim[6] / D
    for i in (1, 2):
        j = 0 if i == 1 else 2
        u = x[4 + i]
        v = (1 + y[4] ** 2 - y[4 + i] ** 2) * a.rate / 2
        r = np.sqrt(max(0.0, x[4] ** 2 - u * u))
        s = np.sqrt(max(0.0, (a.rate * y[4]) ** 2 - v * v))
        gap = max(0.0, t + a.rate * y[4] - np.hypot(r + s, u - v))
        d = max(0.0, (h - x[4]) * (x[4] - l))
        e = max(0.0, np.sqrt(max(0.0, 1.0 - vb[6 + j] ** 2)) - b.C[j] @ y / D)
        la[6] += gap * d / max(0.0001, d + e)
        lb[6 + j] += gap * e / max(0.0001, d + e)

    def best(box, weights):
        weights[box.hi - box.lo < 2] = -1.0
        i = int(np.argmax(weights))
        lo, hi = map(int, box.lim[i])
        pivot = (lo + hi) // 2
        if lo < -0.22 * (hi - lo) and hi > 0.22 * (hi - lo):
            pivot = 0
        return weights[i], i, pivot

    return max((best(box, v), side) for side, (box, v) in enumerate(((a, la), (b, lb))))


def tree(j, depth=60, report=5000, limit=0):
    assert 1 <= j <= 8
    start = perf_counter()
    todo = [(Small(), sr.Box(j), 0)]
    count = leaves = deep = iters = 0
    portion = 0.0
    while todo:
        a, b, d = todo.pop()
        count += 1
        deep = max(deep, d)
        if count % report == 0:
            print(
                0,
                j,
                "nodes",
                count,
                "time",
                round(perf_counter() - start, 2),
                "depth",
                deep,
                "rounds",
                round(iters / count, 2),
                "position",
                round(portion, 6),
                flush=True,
            )
        if a.ok and b.ok:
            pt, its = certify(a, b)
            iters += its
        else:
            pt = None
        if pt is None:
            leaves += 1
            portion += 2.0 ** (-d)
            continue
        if d >= depth or (limit and count >= limit):
            print(
                "open", 0, j, "depth", d, "point", pt[:16].round(5), pt[-4:], flush=True
            )
            return None
        (_, i, pivot), side = choice(a, b, pt)
        for h in (a, b)[side].split(i, pivot):
            todo.append((a, h, d + 1) if side else (h, b, d + 1))
    assert 2 * leaves - count == 1
    print(
        "PASS",
        0,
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
    parser.add_argument("ranges", type=int, nargs="+")
    parser.add_argument("--depth", type=int, default=60)
    parser.add_argument("--report", type=int, default=5000)
    args = parser.parse_args()
    n = 0
    for j in args.ranges:
        result = tree(j, depth=args.depth, report=args.report)
        if result is None:
            raise ArithmeticError(f"Failed pair 0{j}")
        n += result[0]
    print("Verified", len(args.ranges), "near-tip pairs in", n, "nodes", flush=True)


if __name__ == "__main__":
    main()
