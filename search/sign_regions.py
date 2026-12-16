"""Certified one-row supports for sign_schedule.py.

Column order is s, U, F, V, x0, x1, x2, g, 1.
All affine arrays in this file have scale D unless stated otherwise.
"""

from fractions import Fraction as Q
from functools import cache
from math import isqrt

import numpy as np

if __package__:
    from .log_widths import hi, lo
    from .sign_oracle import D, Oracle, check_mode
    from .sign_schedule import BANDS
    from .single_tilt import euler
else:
    from log_widths import hi, lo
    from sign_oracle import D, Oracle, check_mode
    from sign_schedule import BANDS
    from single_tilt import euler

check_mode()
CAP = 8 * D // 25
S, U, F, V, X0, X1, X2, G, O = D * np.eye(9, dtype=np.int64)
X = np.array([X0, X1, X2])
P = np.array([O - S, (S + U) // 2, (S - U) // 2])
M = np.array([F, (V - F) // 2, (-V - F) // 2])
A = O - P - M
B = O - P + M
J = np.array([1, 2, 0])
K = np.array([2, 0, 1])
DEN = np.stack([S - V, S, S + V])
SKEW = np.stack([U - 3 * F, U, U + 3 * F])
DIFF = X - X[J]
PROBES = np.vstack((DEN, SKEW, DIFF, S, U, F, V, U - V, U + V, F - V, F + V))
PRICE = [0, 1, 2, 3, 8]
EDGES = [int(b * D) for b in BANDS]
assert all(b * D == k for b, k in zip(BANDS, EDGES, strict=True))
TILTS = [
    (i, j, k, t)
    for i, s1, s2 in zip(range(3), J.tolist(), K.tolist(), strict=True)
    for t in [Q(0), Q(1, 20), Q(1, 8), Q(7, 20)]
    for j, k in ([(s1, s2), (s2, s1)] if t else [(s1, s2)])
]


def rat(x):
    return np.asarray(x).astype(object) * Q(1, D)


def upper(v):
    """Enclose a rational affine form by a scaled integer upper bound."""
    w = [Q(t) * D for t in v]
    ints = [round(t) for t in w]
    residue = sum(abs(t - q) for t, q in zip(w[:-1], ints[:-1], strict=True))
    ints[-1] = int(-((-(w[-1] + residue)) // 1))
    assert max(map(abs, ints)) < 10**15
    return np.array(ints, dtype=np.int64)


rx, ra, rb, rp, rg, ro = [rat(z) for z in [X, A, B, O - B, G, O]]
WIDE = np.vstack((rx, rg, ra, rb, ro))


@cache
def upper_log(x):
    return hi(Q(x))


@cache
def lower_log(x):
    return lo(Q(x))


@cache
def log_terms(i, j, k, t):
    # Formula (5), cost upper from substitution. In units of L.
    h = (rb[i] + t * rp[k]) / (1 + 2 * t)
    a = Q(2, 3) * ra[i]
    b = Q(2, 3) * h
    u = 2 * (Q(2, 3) + t) * h - rx[i]
    c = rx[i] - a
    gain = upper_log(1 + 2 * t) * ro - 2 * rg - Q(2, 3) * lower_log(1 + 3 * t) * ra[j]
    return a, b, c, u, gain


@cache
def log_cut(i, j, k, t, m, n):
    a, b, c, u, gain = log_terms(i, j, k, t)
    assert m > 0 and n > 0
    # m,n are reciprocal tangent locations in units 1/64.
    q, r = Q(m, 64), Q(n, 64)
    return upper(q * b - (1 + lower_log(q)) * a + r * u - (1 + lower_log(r)) * c + gain)


@cache
def log_arrays():
    return np.array([log_terms(*z) for z in TILTS], dtype=float).transpose(1, 0, 2)


def more_logs(pt, tags=None):
    a, b, c, u, gain = log_arrays() @ pt
    m = np.rint(64 * np.maximum(0.0, a) / np.maximum(0.00001, b)).clip(1, 1024)
    n = np.rint(64 * np.maximum(0.0, c) / np.maximum(0.00001, u)).clip(1, 1024)
    violation = (
        m * b / 64
        - (1 + np.log(m / 64)) * a
        + n * u / 64
        - (1 + np.log(n / 64)) * c
        + gain
    )
    chosen = np.flatnonzero(violation < -0.000003)
    if tags is not None:
        tags.extend([int(z), int(m[z]), int(n[z])] for z in chosen)
    return [log_cut(*TILTS[z], int(m[z]), int(n[z])) for z in chosen]


@cache
def fixed():
    head = np.vstack(
        (
            X,
            O - X,
            X[J] + X[K] - O,
            2 * O - X.sum(axis=0),
            A,
            B,
            O - A,
            O - B,
            B[1:] - B[0],
            3 * X - 2 * A,
            4 * B - 3 * X,
            A + G - X,
            B - G - X,
        )
    )
    rows = []
    for i in range(3):
        for v in [Q(3, 4), Q(7, 8), Q(9, 8), Q(5, 4)]:
            for a, g in ((ra[i], -rg), (rb[i], rg)):
                rows.append(
                    upper(2 * a - rx[i] * (1 + v - v * upper_log(v)) - 2 * v * g)
                )
        for h, r in ((65, 82), (82, 78), (92, 73), (48, 85), (75, 84)):
            for v in (Q(1), Q(93, 100)):
                row = [euler(w, i, Q(h, 100), Q(r, 100), v) for w in WIDE.T]
                rows.append(upper(row))
    for z in TILTS:
        _, _, _, u, _ = log_terms(*z)
        rows.append(upper(u))
        for m, n in [
            (37, 20),
            (52, 32),
            (59, 47),
            (64, 64),
            (70, 84),
            (79, 108),
            (90, 170),
        ]:
            rows.append(log_cut(*z, m, n))
    return np.vstack((head, rows))


def price_strips(i):
    return np.stack((B[0] - EDGES[i] * (O // D), EDGES[i + 1] * (O // D) - B[0]))


@cache
def initial(i):
    return np.vstack((fixed(), price_strips(i)))


@cache
def p_init(i):
    shift = M[J] - M[K]
    return np.vstack(
        (O - A, O - B, B[1:] - B[0], price_strips(i), P, P + shift, P - shift)
    )


def secants(U, limits, kind):
    """One lower secant for min(v,1-v,c), upper for abs or lower for sqrt(1-v^2).

    Move the slope toward zero and anchor on the lower endpoint value for
    a minorant, or the higher endpoint value for a majorant.
    """
    assert kind in ("w", "u", "diff")

    def value(t):
        if kind == "w":
            return min(t, D - t, CAP)
        if kind == "u":
            return abs(t)
        return isqrt(D**2 - t**2)

    out = []
    for row, (l, h) in zip(U, limits.tolist(), strict=True):
        assert l <= h
        a, b = value(l), value(h)
        slope = 0 if h == l else (abs(b - a) * D // (h - l)) * (1 if b >= a else -1)
        left = a * D - slope * l
        right = b * D - slope * h
        if kind == "u":
            v = -((-max(left, right)) // D)
        else:
            v = min(left, right) // D
        assert max(abs(slope), abs(v)) < 10**13
        assert not np.any(row % D)
        line = (row // D) * slope + (O // D) * v
        # For a rounded minorant at an endpoint of value zero, the residual
        # may make it slightly negative. Zero is then exact at that endpoint.
        if kind != "u" and min(slope * l, slope * h) + v * D < 0:
            line = O * 0
        if kind == "u":
            assert slope * l + v * D >= a * D and slope * h + v * D >= b * D
        elif line.any():
            assert 0 <= slope * l + v * D <= a * D and 0 <= slope * h + v * D <= b * D
        out.append(line)
    return np.array(out)


class Box:
    def __init__(self, i, rows=None):
        self.i = i
        self.rows = initial(i) if rows is None else rows
        self.ok = False
        solver = Oracle(self.rows)
        lim = []
        for probe in PROBES:
            lo, _ = solver.trial(-probe)
            if lo is None:
                return
            hi, _ = solver.trial(probe)
            if hi is None:
                return
            lim.append((-lo, hi))
        # P_i(k) in [0,1] implies 1-P0(k) in [0,1] and |P1(k)-P2(k)|<=1.
        # The distance differences are also in [-1,1]. All remaining rows
        # have absolute value <= 2 on the physical region.
        self.lim = np.array(lim, dtype=np.int64)
        self.lo, self.hi = self.lim.T
        self.lo[:3] = np.maximum(self.lo[:3], 0)
        self.lo[:9] = np.maximum(self.lo[:9], -D)
        self.hi[:9] = np.minimum(self.hi[:9], D)
        self.lo[:] = np.maximum(self.lo, -2 * D)
        self.hi[:] = np.minimum(self.hi, 2 * D)
        if (self.lo > self.hi).any():
            return
        self.ok = True
        G = np.vstack(
            [PROBES - self.lo[:, None] * (O // D), self.hi[:, None] * (O // D) - PROBES]
        )
        E = np.vstack((p_init(i), G[~np.any(G[:, 4:8], axis=1)]))
        assert not E[:, 4:8].any()
        self.E = E[:, PRICE]
        self.W = secants(DEN, self.lim[:3], "w")
        self.U = secants(SKEW, self.lim[3:6], "u")
        self.C = secants(DIFF, self.lim[6:9], "diff")

    def split(self, index, pivot):
        assert type(pivot) is int and self.lo[index] < pivot < self.hi[index]
        eq = PROBES[index] - pivot * (O // D)
        for v in (eq, -eq):
            yield Box(self.i, np.vstack((self.rows, v)))
