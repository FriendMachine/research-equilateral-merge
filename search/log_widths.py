"""Rational checks of the one- and two-width log profile comparisons."""

from fractions import Fraction as F


def log_interval(x):
    # Range reduction to [1,2] then 2 atanh of a rational in [0,1/3].
    assert x > 0
    if x < 1:
        a, b = log_interval(1 / x)
        return -b, -a
    if x > 2:
        a, b = log_interval(x / 2)
        u, v = log_interval(F(2))
        return a + u, b + v
    t = (x - 1) / (x + 1)
    assert 0 <= t <= F(1, 3)
    n = 14
    lower = 2 * sum(t ** (2 * i + 1) / (2 * i + 1) for i in range(n))
    return lower, lower + 2 * t ** (2 * n + 1) / ((2 * n + 1) * (1 - t * t))


def lo(x):
    return log_interval(x)[0]


def hi(x):
    return log_interval(x)[1]


def budget(row):
    x, g, A, B = row
    assert F(1, 2) < x < F(2, 3)
    assert sum(A) == sum(B) == 2 and max(A + B) <= 1
    for a, b in zip(A, B, strict=True):
        assert 2 * g < x * lo(2 * b / x - 1)
        assert -2 * g < x * lo(2 * a / x - 1)
        assert (a * hi(a / b) - a + b) / 3 < b - x - g
        assert 0 < 2 * a / 3 < x and 4 * b / 3 > x


def optimized(row, i, log):
    x, g, A, B = row
    a = 2 * A[i] / 3
    return a * log(B[i] / A[i]) + (x - a) * log((4 * B[i] / 3 - x) / (x - a)) - 2 * g


def failure(row, i, j, r, t):
    x, g, A, B = row
    h = 3 - i - j
    c = (3 * B[i] + (t - 1) * (1 - B[h])) / (2 * t + 1)
    lhs = 2 * g + 2 * (A[i] * lo(r) + A[j] * lo(t)) / 3
    rhs = hi((2 * t + 1) / 3) + x * hi(2 * (r + t + 1) * c / (3 * x) - 1)
    return lhs - rhs


def example(x, g, a, b):
    return (
        F(x, 100),
        F(g, 100),
        [F(a, 100)] * 2 + [F(100 - a, 50)],
        [F(b, 100)] * 2 + [F(100 - b, 50)],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    first = example(59, 6, 57, 66)
    second = example(58, -2, 68, 57)
    for row in first, second:
        budget(row)
    assert optimized(first, 2, hi) < -F(1, 5)
    assert failure(first, 2, 0, F(24), F(1)) > F(1, 5)
    assert min(optimized(second, i, lo) for i in range(3)) > F(1, 250)
    assert failure(second, 0, 1, F(2), F(3, 2)) > F(17, 1000)
    print("Both separations certified. Shortfalls above 1/5 and 17/1000.")
