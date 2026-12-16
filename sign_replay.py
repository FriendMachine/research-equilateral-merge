"""Standalone exact replay of the nine price ranges (Python standard library).

From a directory of sign_export.py transcripts, check all 49 proof trees.
Giving individual two-digit codes (or codes ending in h) checks only those
trees. No imports from the search, numerical optimizer, or array library.
See Sections 6–8 of Merging spectral sites at a tight equilateral triangle.
"""

import argparse
import gzip
import json
from fractions import Fraction as Q
from functools import cache, lru_cache
from itertools import combinations_with_replacement, pairwise
from math import isqrt
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions must be enabled")

D = 12600000
W = 100000000
CAP = 8 * D // 25
BANDS = [
    Q(0),
    Q(1, 14),
    Q(235, 1000),
    Q(320, 1000),
    Q(380, 1000),
    Q(445, 1000),
    Q(510, 1000),
    Q(565, 1000),
    Q(615, 1000),
    Q(2, 3),
]
MIX = [
    (2689, (3, 1), 4, 504),
    (12394, 2, (5, 1), 504),
    (1957, 6, 504),
    (1493, 40, (471, 23)),
    (1872, (59, 3), 68, 384),
    (898, (3, 1), 508),
    (4156, (3, 1), 60, 448),
    (1498, 2, 128, (381, 257)),
    (32, 2, 220, (289, 33)),
    (1878, (127, 113), 384),
    (760, 6, (25, 1), 480),
    (2, (143, 129), 368),
    (6904, 2, (13, 1), 496),
    (642, 4, (11, 9), 496),
    (3221, (3, 1), 12, 496),
    (5843, 32, (479, 31)),
    (1167, (511, 31)),
    (2791, (3, 1), 188, 320),
    (34, 128, (382, 102)),
    (4736, (31, 3), 480),
    (8793, (3, 1), 28, 480),
    (4722, (11, 9), 20, 480),
    (2412, (63, 3), 448),
    (948, (7, 5), 128, 376),
    (5522, 2, 8, (117, 5), 384),
    (31, (255, 15), 256),
    (1666, 2, 248, (261, 5)),
    (71, 120, (391, 7)),
    (130, 56, 64, (391, 7)),
    (482, 4, 128, (379, 99)),
    (807, (231, 7), 280),
    (594, 40, 128, (342, 70)),
    (3252, 112, (399, 15)),
    (1199, 252, (258, 2)),
    (317, 48, (463, 15)),
    (1048, 4, (123, 3), 384),
    (4380, 6, 128, 376),
    (2561, 40, 80, (391, 7)),
    (204, (223, 193), 288),
    (1196, 2, 188, (321, 65)),
    (1527, 2, (25, 1), 128, (356, 100)),
    (1853, 14, 496),
    (616, (9, 1), (118, 6), 384),
    (450, 2, 188, 320),
    (254, 40, 64, 128, (279, 7)),
]


assert all((b * D).denominator == 1 for b in BANDS)
EDGES = [int(b * D) for b in BANDS]
assert EDGES[0] == 0 and EDGES[1] * 14 == D and 3 * EDGES[-1] == 2 * D
assert all(a < b for a, b in pairwise(EDGES))


@cache
def schedule(i, j):
    # Check disjoint blocks and calculate the mixture, then round down.
    assert 0 <= i <= j <= 8
    total = 0
    cost = slope = Q(0)
    for mult, *actions in MIX:
        assert mult > 0
        total += mult
        seen = set()
        for item in actions:
            metric = isinstance(item, int)
            mask = item if metric else item[0]
            assert 1 <= mask < 512
            indices = {k for k in range(9) if mask & (1 << k)}
            assert not (seen & indices)
            seen.update(indices)
            if {i, j} <= indices:
                if metric:
                    price = BANDS[max(indices) + 1] - BANDS[min(indices)] / 4
                    root = Q(53033, 50000)
                    assert root > 0 and 8 * root**2 <= 9 and price > 0
                    cost -= mult * Q(58, 25)
                    slope += mult * Q(58, 25) * root / price
                else:
                    l = bool((1 << i) & item[1])
                    r = bool((1 << j) & item[1])
                    cost += mult * (1 if l != r else -1)
    assert total == 100002 and slope >= 0
    return D * cost // total, D * slope // total


def check_mixture():
    """Verify the sign blocks, range-zero slopes and the three sums in §8.1."""
    assert len(MIX) == 45
    pairs = list(combinations_with_replacement(range(9), 2))
    lower = dict.fromkeys(pairs, 0)
    vector = (227, 257, 203, 66, 193, 79, 145, 376, 389)
    first = [0] * 9
    second = total = 0
    for weight, *blocks in MIX:
        assert type(weight) is int and weight > 0
        total += weight
        used = 0
        prescribed = False
        for action in blocks:
            if type(action) is int:
                mask, plus = action, None
            else:
                mask, plus = action
                assert type(plus) is int and 0 < plus < mask and not (plus & ~mask)
            assert type(mask) is int and 0 < mask < 512 and not (used & mask)
            used |= mask
            indices = [i for i in range(9) if mask & (1 << i)]
            for i, j in combinations_with_replacement(indices, 2):
                # A metric block contributes at worst -1 to the correlation.
                opposite = plus is None or ((plus >> i) ^ (plus >> j)) & 1
                lower[i, j] += -weight if opposite else weight
            if plus is not None and not prescribed:
                prescribed = True
                signs = {i: (1 if plus & (1 << i) else -1) for i in indices}
                d = sum(vector[i] * sign for i, sign in signs.items())
                second += weight * d * d
                for i, sign in signs.items():
                    first[i] += weight * d * sign
    assert total == 100002
    minimum = total + min(lower.values())
    assert minimum == 31756 > Q(5 * total, 16)
    assert second == 249353661 < 2500 * total
    assert min(first) == 125051 > Q(5 * total, 4)
    for i, j in pairs:
        alpha, beta = schedule(i, j)
        if i == 0 and j:
            assert alpha > 0 and beta == 0
    print("Checked 45 rows, 45 range pairs and Section 8.1 sums:", minimum, second, min(first))


class Form(dict):
    """Sparse affine form, key -1 for the constant. Scale D unless indicated."""

    def __add__(self, b):
        result = Form(self)
        for k, t in b.items():
            result[k] = result.get(k, 0) + t
        return result

    def __neg__(self):
        return Form({k: -t for k, t in self.items()})

    def __sub__(self, b):
        return self + (-b)

    def __mul__(self, q):
        return Form({k: q * t for k, t in self.items()})

    __rmul__ = __mul__

    def __truediv__(self, n):
        return self * Q(1, n)

    def exact(self, d):
        assert d > 0 and all(t % d == 0 for t in self.values())
        return Form({k: t // d for k, t in self.items()})

    def place(self, side):
        # Embed a local row in the pair vector.
        assert side in (0, 1)
        if not side:
            return self
        return Form({(k + 8 if k != -1 else k): t for k, t in self.items()})

    def clean(self):
        return Form({k: t for k, t in self.items() if t})


def rounded(form, den=None):
    """Majorize form/den on the unit box, or form if denominator omitted."""
    c = form.get(-1, 0)
    ret = Form()
    for i, t in form.items():
        if i == -1:
            continue
        if den is None:
            assert isinstance(t, (int, Q))
            a = round(t)
            c += abs(t - a)
        else:
            assert type(t) is int and type(den) is int and den > 0
            a = (t + den // 2) // den
            c += abs(t - den * a)
        if a:
            ret[i] = a
    b = -((-c) // (1 if den is None else den))
    if b:
        ret[-1] = b
    return ret


def product(a, b):
    """Multiply two single-site forms in the first four local coordinates."""
    v = Form()
    for i, p in a.items():
        if not p:
            continue
        assert -1 <= i < 4
        for j, q in b.items():
            if not q:
                continue
            assert -1 <= j < 4
            if j < 0:
                k = i
            elif i < 0:
                k = 8 + j
            else:
                k = 16 + 4 * i + j
            v[k] = p * q
    return v


def dual(target, proof, source, dimension):
    """Upper bound a scaled target by a nonnegative combination of rows."""
    assert type(proof) is list and len(proof) % 2 == 0
    acc = [0] * (dimension + 1)
    for j, t in target.items():
        acc[j] = t * W
    for k in range(0, len(proof), 2):
        tag, w = proof[k : k + 2]
        assert type(w) is int and w >= 0
        if type(tag) is list:
            assert all(type(n) is int for n in tag)
        else:
            assert type(tag) is int and tag >= 0
        row = source(tag)
        for j, v in row.items():
            assert type(v) is int and -1 <= j < dimension
            acc[j] += w * v
    return -((-(acc[-1] + sum(map(abs, acc[:-1])))) // W)


S, U, F, V, X0, X1, X2, G = [Form({i: D}) for i in range(8)]
X = (X0, X1, X2)
O = Form({-1: D})
ONE = Form({-1: 1})
T, H, Z = (Form({i: D}) for i in range(32, 35))
P = (O - S, (S + U).exact(2), (S - U).exact(2))
f = (F, (V - F).exact(2), (-F - V).exact(2))
A = [O - p - q for p, q in zip(P, f, strict=True)]
B = [O - p + q for p, q in zip(P, f, strict=True)]
DEN = (S - V, S, S + V)
SKEW = (U - 3 * F, U, U + 3 * F)
SMALL = (O - V, O, O + V)
DIFF = (X0 - X1, X1 - X2, X2 - X0)
LAST = (U, F, V, U - V, U + V, F - V, F + V)
# Slot 9 repeats slot 1 for the recorded split indices. Both use the same S.
REG = (*DEN, *SKEW, *DIFF, S, *LAST)
NEAR = (*SMALL, *SKEW, *X, X1 + X2, *LAST)


@cache
def log_bounds(x):
    x = Q(x)
    assert x > 0
    if x < 1:
        low, high = log_bounds(1 / x)
        return -high, -low
    if x > 2:
        a, b = log_bounds(x / 2)
        c, d = log_bounds(Q(2))
        return a + c, b + d
    # 2 atanh((x-1)/(x+1)), with tail bounded by a geometric sum.
    u = (x - 1) / (x + 1)
    assert 0 <= u <= Q(1, 3)
    t = 2 * u
    acc = Q(0)
    for n in range(1, 29, 2):
        acc += t / n
        t *= u * u
    return acc, acc + t / (29 * (1 - u * u))


def lo(x):
    return log_bounds(x)[0]


def hi(x):
    return log_bounds(x)[1]


TILTS = []
for out in range(3):
    for delta in (Q(0), Q(1, 20), Q(1, 8), Q(7, 20)):
        for step in (1, -1) if delta else (1,):
            TILTS.append((out, (out + step) % 3, (out - step) % 3, delta))
POINTS = ((37, 20), (52, 32), (59, 47), (64, 64), (70, 84), (79, 108), (90, 170))


@cache
def logparts(index):
    i, j, k, t = TILTS[index]
    h = (B[i] + t * (O - B[k])) / (1 + 2 * t)
    a = 2 * A[i] / 3
    b = 2 * h / 3
    c = X[i] - a
    u = 2 * (Q(2, 3) + t) * h - X[i]
    gain = hi(1 + 2 * t) * O - 2 * G - Q(2, 3) * lo(1 + 3 * t) * A[j]
    return a, b, c, u, gain


def reduce_at_tip(row):
    if row.get(-1, 0) + row.get(5, 0) + row.get(6, 0) != 0:
        return None
    v = Form(row)
    v[-1] = v.pop(0, 0)
    for j in (5, 6):
        v[j] = -v.get(j, 0)
    return v.clean()


@lru_cache(maxsize=8192)
def tangent(idx, m, n, small=False):
    assert 0 <= idx < len(TILTS) and 1 <= m <= 1024 and 1 <= n <= 1024
    a, b, c, u, gain = logparts(idx)
    x, y = Q(m, 64), Q(n, 64)
    row = x * b - (1 + lo(x)) * a + y * u - (1 + lo(y)) * c + gain
    if small:
        assert idx == 0
        row = reduce_at_tip(row)
        assert row is not None
    return rounded(row)


def euler(i, h, r, v):
    z = (2 + h) / 3
    q = 1 + (h - 1) * r
    assert 0 < h < 1 and 0 <= r <= 1 and v > 0
    floor = (A[i] + Q(3, 2) * (h - 1) * r * r * X[i]) / (q * q)
    ceiling = 2 * G + (hi(q) + 1 / q - 1) * X[i] + 2 * (h - 1) * A[i] / (3 * q)
    base = (lo(z) + lo(h) / 3) * O
    others = X[(i + 1) % 3] + X[(i + 2) % 3]
    return rounded(
        z * (2 * O - h * floor)
        - (1 + v - v * hi(v)) * others / 2
        + v * (ceiling - base)
    )


def initial_rows():
    rows = [
        *X,
        *(O - x for x in X),
        X1 + X2 - O,
        X2 + X0 - O,
        X0 + X1 - O,
        2 * O - X0 - X1 - X2,
        *A,
        *B,
        *(O - a for a in A),
        *(O - b for b in B),
        B[1] - B[0],
        B[2] - B[0],
        *(3 * X[i] - 2 * A[i] for i in range(3)),
        *(4 * B[i] - 3 * X[i] for i in range(3)),
        *(A[i] + G - X[i] for i in range(3)),
        *(B[i] - G - X[i] for i in range(3)),
    ]
    for i in range(3):
        for v in (Q(3, 4), Q(7, 8), Q(9, 8), Q(5, 4)):
            for a, g in ((A[i], -G), (B[i], G)):
                rows.append(rounded(2 * a - (1 + v - v * hi(v)) * X[i] - 2 * v * g))
        for h, r in ((65, 82), (82, 78), (92, 73), (48, 85), (75, 84)):
            for v in (Q(1), Q(93, 100)):
                rows.append(euler(i, Q(h, 100), Q(r, 100), v))
    for index in range(len(TILTS)):
        rows.append(rounded(logparts(index)[3]))
        rows.extend(tangent(index, m, n) for m, n in POINTS)
    return tuple(v.clean() for v in rows)


FIXED = initial_rows()


def strip(i):
    return B[0] - EDGES[i] * ONE, EDGES[i + 1] * ONE - B[0]


def probabilities(i):
    d = [f[1] - f[2], f[2] - f[0], f[0] - f[1]]
    return (
        *(O - v for v in A),
        *(O - v for v in B),
        B[1] - B[0],
        B[2] - B[0],
        *strip(i),
        *P,
        *(P[j] + d[j] for j in range(3)),
        *(P[j] - d[j] for j in range(3)),
    )


@cache
def initial(i):
    if i:
        return (*FIXED, *strip(i))
    reduced = [reduce_at_tip(v) for v in (*FIXED, *strip(0), *probabilities(0))]
    return (
        *(v for v in reduced if v is not None),
        *(SMALL[j] + SKEW[j] for j in range(3)),
        *(SMALL[j] - SKEW[j] for j in range(3)),
        O - 3 * F,
        O + 3 * F,
        2 * X0 - O,
        O - X0,
        *(tangent(0, m, n, True) for m, n in POINTS),
    )


def support(i, rows, proof):
    # The two bounds on each probe are themselves checked by integer duals.
    assert type(proof) is list and type(proof[0]) is int
    if proof[0] == 1:
        assert len(proof) == 2
        assert dual({}, proof[1], rows.__getitem__, 8) < 0
        return None
    probes = REG if i else NEAR
    assert proof[0] == 0 and len(proof) == 1 + 2 * len(probes)
    result = []
    for j, q in enumerate(probes):
        l = -dual(-q, proof[1 + 2 * j], rows.__getitem__, 8)
        h = dual(q, proof[2 + 2 * j], rows.__getitem__, 8)
        l, h = max(-2 * D, l), min(2 * D, h)
        if i:
            if j < 9:
                l, h = max(-D, l), min(D, h)
            if j < 3:
                l = max(0, l)
        else:
            if 6 <= j < 9:
                l, h = max(0, l), min(D, h)
            if j == 11:
                l, h = max(-D // 3, l), min(D // 3, h)
        if l > h:
            return None
        result.append((l, h))
    return result


def secant(q, domain, kind):
    # Any secant satisfying the endpoint tests is valid.
    l, h = domain

    def value(t):
        if kind == "w":
            return min(t, D - t, CAP)
        if kind == "abs":
            return abs(t)
        assert kind == "circle"
        return isqrt(D * D - t * t)

    a, b = value(l), value(h)
    slope = 0 if l == h else int(Q((b - a) * D, h - l))
    m, n = a * D - slope * l, b * D - slope * h
    if kind == "abs":
        c = -((-max(m, n)) // D)
        assert c * D >= max(m, n)
    else:
        c = min(m, n) // D
        if c * D + min(l * slope, h * slope) < 0:
            return Form()
        assert c * D <= min(m, n)
    return slope * q.exact(D) + c * ONE


class Site:
    def __init__(self, i, path, proof):
        self.i = i
        self.probes = REG if i else NEAR
        extras = tuple(sign * (self.probes[index] - n * ONE) for index, n, sign in path)
        self.rows = initial(i) + extras
        self.bounds = support(i, self.rows, proof)
        if self.bounds is not None and not i:
            # The upper strip row has a nonzero constant at the tip, so
            # reduce_at_tip omits it. Use s(1+F) <= 1/14 here instead.
            self.rate = 14 * (D + self.bounds[11][0]) // D
            assert 9 <= self.rate <= 18

    def interval_forms(self, indices):
        low = [self.probes[k] - self.bounds[k][0] * ONE for k in indices]
        high = [self.bounds[k][1] * ONE - self.probes[k] for k in indices]
        return low + high

    @property
    def factors(self):
        if hasattr(self, "_factors"):
            return self._factors
        extra = self.interval_forms(range(len(self.probes)))

        def allowed(v):
            return all(not v.get(j, 0) for j in range(4, 8))

        if self.i:
            factors = [*probabilities(self.i), *(v for v in extra if allowed(v))]
        else:
            raw = [
                v
                for v in (*self.rows, *extra)
                if allowed(v) and all(abs(x) <= 4 * D for x in v.values())
            ]
            keys = (0, 1, 2, 3, -1)
            unique = sorted({tuple(v.get(k, 0) for k in keys) for v in raw})
            factors = [
                Form(dict(zip(keys, row, strict=True))).clean() for row in unique
            ]
        self._factors = factors
        return factors

    def sec(self, k):
        assert self.i or 3 <= k < 6
        kind = ("w", "abs", "circle")[k // 3]
        return secant(self.probes[k], self.bounds[k], kind)


def prod(a, b):
    return product(a, b).exact(D)


def dot(xs, ys):
    return sum((prod(x, y) for x, y in zip(xs, ys, strict=True)), Form())


RAW = T - O + dot(P, P) + 2 * dot(f, f)
DIRECT = (
    dot(A, [O - b for b in B]) + G - G.place(1) - T,
    dot([O - b for b in B], A) - G + G.place(1) - T,
)
GEOMETRY = (
    B[0].place(1) - B[0],
    4 * B[0].place(1) - B[0] - 3 * T,
    *(x + x.place(1) - T for x in X),
    *(T - x + x.place(1) for x in X),
    *(T + x - x.place(1) for x in X),
)


def sign_constraint(a, b, k):
    # Both orientations rewrite the inequality at scale 12 D^2.
    assert 0 <= k < 26 and (a.i or k < 8)
    total = Form()
    for s in range(3):
        uv = product(SKEW[s], SKEW[s])
        absolute = product(a.sec(s + 3), b.sec(s + 3))
        if k < 8:
            ww = product(a.sec(s) if a.i else SMALL[s], b.sec(s))
            total += 6 * ww + uv - absolute if k & (1 << s) else 4 * ww
        else:
            choices = (CAP * ONE, DEN[s], O - DEN[s])
            i, j = divmod((k - 8) % 9, 3)
            ww = product(choices[i], choices[j])
            total += 8 * ww if k < 17 else 6 * ww + uv + absolute
    residual = 12 * D * H - total
    return rounded(residual if k < 8 else -residual, 12 * D)


def planes(a, b, t0, t1):
    # Range of each w, then of J. All endpoint arithmetic is outward.
    def amplitudes(site):
        return [(min(l, D - h, CAP), min(h, D - l, CAP)) for l, h in site.bounds[:3]]

    pairs = list(zip(amplitudes(a), amplitudes(b), strict=True))
    low = sum(x[0] * y[0] for x, y in pairs) // (3 * D)
    high = -((-2 * sum(x[1] * y[1] for x, y in pairs)) // (3 * D))
    alpha, beta = schedule(a.i, b.i)
    result = [H - low * ONE, high * ONE - H, RAW - Z + H]
    for t, j in ((t0, low), (t1, high)):
        slope = beta * j // D
        offset = alpha + beta * t // D
        c = -((-beta * t * j) // (D * D))
        result.append(RAW - Z - offset * H.exact(D) - slope * T.exact(D) + c * ONE)
    return result


def harmonic(a, b):
    l, h = a.bounds[1]
    u, v = b.bounds[1]
    h = max(h, l + D // 1000)
    v = max(v, u + D // 1000)
    # Bilinear interpolation using the four corner weights.
    top = Form()
    for x, wx in ((l, h * ONE - S), (h, S - l * ONE)):
        for y, wy in ((u, v * ONE - S), (v, S - u * ONE)):
            top += (x * y // (x + y) if x + y else 0) * product(wx, wy)
    den = (h - l) * (v - u)
    under = Form({k: q // den for k, q in top.items()})
    slack = (S - X0).exact(D)
    m = max(0, D - max(h, v))
    z = 2 * (S + S.place(1) - T) - under - m * (slack + slack.place(1))
    w = (2 * O - X1 - X2 - S).exact(D)
    c = (2 * D - h) * u // (2 * (h + u))
    d = (2 * D - v) * l // (2 * (v + l))
    center = 2 * z - prod(S, S) - 2 * c * w - 2 * d * w.place(1)
    cross = prod(S, U) + prod(U, S)
    return [
        center,
        rounded((h + v) * z - D * cross, D),
        rounded((h + v) * z + D * cross, D),
    ]


def chord_site(a, i, j, m, beta):
    assert 0 <= m <= D and 0 <= beta <= 64 * D
    if j == (i + 1) % 3:
        edge = i
    else:
        assert i == (j + 1) % 3
        edge = j
    line = a.sec(edge + 6)
    if max(map(abs, line.values()), default=0) > 120 * D:
        return X[i] + m * ONE
    sub = beta * isqrt(m * (D - m)) // D
    cos = isqrt(D * D + beta * beta) + 1
    assert cos * cos >= D * D + beta * beta
    y = ((D - m) * X[i] + m * X[j]).exact(D)
    return rounded(cos * y - sub * line, D)


def tiny_chord(a, b, i, m, tangent, beta):
    assert i in (1, 2) and 0 < tangent <= 32 * D
    l, h = a.bounds[6]
    r = a.rate
    z = r * m
    sq = (l + h) * X0 - l * h * ONE - 2 * z * X[i] + (z * z + tangent * tangent) * ONE
    return (
        rounded(sq, 2 * tangent) + r * (chord_site(b, 0, i, m, beta) - X0).place(1) - T
    )


def tiny_direct(a, b):
    h = schedule(0, b.i)
    assert h[1] == 0 and h[0] > 0
    penalty = h[0] * H.exact(D) + Z
    C = -O + (3 * S.place(1) + prod(U, U)).exact(2) + 3 * prod(F, F) + prod(V, V)
    eta = (9 * prod(F, F) + 3 * prod(V, V)).exact(2)
    delta = G - F + (3 * prod(F, S) - 3 * F.place(1) - prod(V, U) + prod(U, V)).exact(2)
    u = T + C - a.rate * (S - X0).place(1) - penalty
    v = eta - penalty
    gap = delta - a.rate * (G - F).place(1)
    return [X0 - T, u, v, u + v + gap, u + v - gap]


class Pair:
    def __init__(self, a, b, lo_, hi_):
        self.a, self.b = a, b
        self.l, self.h = lo_, hi_

    def adaptive(self, tag):
        a, b = self.a, self.b
        kind, *data = tag
        if kind == 0:
            i, j = data
            assert 0 <= i < len(a.factors) and 0 <= j < len(b.factors)
            return rounded(product(a.factors[i], b.factors[j]), D)
        if kind == 1:
            i, m, p, q = data
            assert a.i and 0 <= i < 3
            j = (i + 1) % 3
            return chord_site(a, i, j, m, p) + chord_site(b, i, j, m, q).place(1) - T
        if kind == 2:
            assert not a.i
            return tiny_chord(a, b, *data)
        assert kind == 3
        side, index, m, n = data
        assert side in (0, 1)
        return tangent(index, m, n, not a.i and not side).place(side)

    def row(self, tag):
        a, b = self.a, self.b
        if type(tag) is list:
            return self.adaptive(tag)
        assert type(tag) is int and tag >= 0
        for k, site in enumerate((a, b)):
            if tag < len(site.rows):
                return site.rows[tag].place(k)
            tag -= len(site.rows)
        if not a.i:
            if tag < 5:
                return tiny_direct(a, b)[tag]
            if tag < 13:
                return sign_constraint(a, b, tag - 5)
            i, j = divmod(tag - 13, 6)
            use = [10, 11, 12]
        else:
            if tag < 2:
                return DIRECT[tag]
            if tag == 2:
                return T - self.l * ONE
            if tag == 3:
                return self.h * ONE - T
            if tag < 15:
                return GEOMETRY[tag - 4]
            if tag < 41:
                return sign_constraint(a, b, tag - 15)
            if tag < 46:
                return planes(a, b, self.l, self.h)[tag - 41]
            if tag >= 110:
                return harmonic(a, b)[tag - 110]
            i, j = divmod(tag - 46, 8)
            use = [1, 4, 11, 12]
        return rounded(product(a.interval_forms(use)[i], b.interval_forms(use)[j]), D)


def codes():
    for i, j in combinations_with_replacement(range(9), 2):
        if not j:
            continue  # 00 has the analytic estimate.
        yield f"{i}{j}"
        if i and 4 * EDGES[j + 1] - EDGES[i] > 3 * (3 * D // 4):
            yield f"{i}{j}h"


def check(stream, code):
    assert code in set(codes())
    i, j = map(int, code[:2])
    end = (4 * EDGES[j + 1] - EDGES[i]) // 3 + 1
    mid = 3 * D // 4
    root = (mid, end) if code.endswith("h") else (0, min(end, mid))
    assert 0 <= root[0] < root[1] <= D
    saved = {}
    count = leaves = deep = 0

    def site(k, path, pr):
        key = (k, path)
        if pr is not None:
            assert key not in saved
            saved[key] = Site(k, path, pr)
        return saved[key]

    def visit(left, right, low, high, d):
        nonlocal count, leaves, deep
        count += 1
        deep = max(deep, d)
        assert d <= 60

        def reject(_):
            raise ValueError("Noninteger in proof")

        entry = json.loads(next(stream), parse_float=reject, parse_constant=reject)
        assert type(entry) is list and type(entry[0]) is int
        if entry[0] == 3:
            _, pa, pb, proof = entry
            leaves += 1
            a = site(i, left, pa)
            b = site(j, right, pb)
            if a.bounds is None or b.bounds is None:
                assert proof is None
                return
            assert type(proof) is list and type(proof[0]) is int and proof[0] in (0, 1)
            # Either a strict contradiction or a nonpositive shortfall.
            contradiction = proof[0]
            target = Form() if contradiction else Z
            bound = dual(target, proof[1:], Pair(a, b, low, high).row, 35)
            assert bound < 0 if contradiction else bound <= 0, (code, count, bound)
            return
        side, idx, pivot = entry
        assert type(idx) is type(pivot) is int
        if side == 2:
            assert i and low < pivot < high
            visit(left, right, pivot, high, d + 1)
            visit(left, right, low, pivot, d + 1)
        else:
            assert side in (0, 1) and 0 <= idx < 17 and -2 * D <= pivot <= 2 * D
            for sign in (-1, 1):
                path = ((idx, pivot, sign),)
                if side:
                    visit(left, right + path, low, high, d + 1)
                else:
                    visit(left + path, right, low, high, d + 1)

    visit((), (), *root, 0)
    assert next(stream, None) is None and 2 * leaves - 1 == count
    n = len(saved)
    saved.clear()
    return count, leaves, deep, n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("codes", nargs="*")
    args = parser.parse_args()
    check_mixture()
    cases = args.codes or list(codes())
    total = leaves = regions = 0
    for code in cases:
        assert code in set(codes())
        with gzip.open(args.directory / (code + ".jsonl.gz"), "rb") as proof:
            n, l, d, r = check(proof, code)
        total += n
        leaves += l
        regions += r
        print("PASS", code, n, l, d, r, flush=True)
    print(
        "Complete" if sorted(cases) == sorted(codes()) else "Partial",
        "replay:",
        len(cases),
        "trees,",
        total,
        "nodes,",
        leaves,
        "leaves,",
        regions,
        "site regions",
    )


if __name__ == "__main__":
    main()
