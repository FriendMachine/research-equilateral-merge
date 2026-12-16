"""Affine and separately affine tests at a single changed tip width.

Use fractions on (x0,x1,x2,g,A0,A1,A2,B0,B1,B2,1) in side units.
The common preferred tip for pair tests is 0. Run with assertions enabled.
"""

from fractions import Fraction as Q
from itertools import product

if __package__:
    from .log_widths import hi, lo
else:
    from log_widths import hi, lo


def tangents(w, i, h, r):
    # Return the price tangent and an upper bound for the new height.
    assert 0 <= r <= 1 and h > 0
    x, g, A = w[i], w[3], w[4 + i]
    u = 1 + (h - 1) * r
    L = (A + Q(3, 2) * x * (h - 1) * r**2) / u**2
    H = 2 * g + x * (hi(u) + 1 / u - 1) + 2 * (h - 1) * A / (3 * u)
    return L, H


def euler(w, i, h, r, v=Q(1)):
    """A row must have nonnegative residual. Homogeneous in w."""
    assert 0 < h < 1 and v > 0
    L, H = tangents(w, i, h, r)
    z = (h + 2) / 3
    base = (lo(z) + lo(h) / 3) * w[10]
    X = w[(i + 1) % 3] + w[(i + 2) % 3]
    return z * (2 * w[10] - h * L) - (1 + v - v * hi(v)) * X / 2 - v * (base - H)


def uniform(w, u):
    return sum(w[4 + i] * (u[10] - u[7 + i]) for i in range(3))


def tilt(w, u, i, h, r):
    """Return upper price, then upper directed distance. Bilinear in w,u."""
    L, H = tangents(w, i, h, r)
    b0 = u[10] - u[7]
    bi = u[10] - u[7 + i]
    c = b0 + (1 / h - 1) * bi if h < 1 else (u[10] - 2 * b0) / h
    A = w[4 + i]
    G = (h + 2) / 3 * (uniform(w, u) + (1 - h) * c * A + (bi - h * c) * (L - A))
    floor = 2 * u[3] + Q(2, 3) * u[4 + i] * lo(h)
    return G, G + (H * u[10] - w[10] * floor) / 2


def row(x, g, a, b, n):
    assert sum(a) == sum(b) == n and b[0] == max(b)
    return [Q(z, n) for z in [*x, g, *[n - t for t in a + b], n]]


def examples():
    w = row([5170, 6810, 6810], -45, [4775, 3130, 2095], [3700, 3190, 3110], 10000)
    assert sum(w[4:7]) == sum(w[7:10]) == 2
    for i in range(3):
        assert w[4 + i] >= w[i] - w[3] and w[7 + i] >= w[i] + w[3]
        assert 2 * w[4 + i] <= 3 * w[i]
    gap = euler(w, 2, Q(82, 100), Q(78, 100))
    assert gap < -Q(9, 1000)
    print("Euler slack", float(gap))
    w = row(
        [54787, 71582, 54787],
        -2171,
        [36936, 26179, 36885],
        [46043, 7918, 46039],
        100000,
    )
    u = row(
        [68424, 45812, 68424],
        -5275,
        [25872, 48256, 25872],
        [35788, 28425, 35787],
        100000,
    )
    t = Q(69, 100)
    for l, m in ((w, u), (u, w)):
        assert uniform(l, m) + l[3] - m[3] > t
    gap = tilt(u, w, 1, Q(81, 100), Q(72, 100))[1] - t
    assert gap < -Q(76, 10000)
    print("Directed slack", float(gap))


def scalar():
    count = 0
    for j, k, h in product(
        range(1, 21), range(21), [Q(17, 25), Q(81, 100), Q(91, 100), Q(117, 100)]
    ):
        a, r = Q(j, 20), Q(k, 20)
        u = 1 + (h - 1) * r
        actual = 1 + (h - 1) * a
        assert actual > 0 and u > 0
        # x=2/3, A=a.
        T = (a + (h - 1) * r * r) / (u * u)
        assert a / actual - T == (1 - h) * (a - r) ** 2 / (actual * u * u)
        count += 1
    print("Tangent identities", count)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    examples()
    scalar()
