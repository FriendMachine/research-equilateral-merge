"""The finite sign schedule. Unlisted indices have independent signs.

An integer entry gives the bit mask of a block with metric signs.
A pair (mask, positives) prescribes a common fair sign on positives
and its negative on the rest of mask. Different blocks are independent.
"""

from fractions import Fraction as Q
from functools import cache
from itertools import pairwise

if __package__:
    from .sign_oracle import D, check_mode
else:
    from sign_oracle import D, check_mode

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


@cache
def price_line(i, j):
    """Lower bound on negative correlation, offset and slope in units 1/D."""
    check_mode()
    assert all(b * D == int(b * D) for b in BANDS)
    assert 0 <= i <= j < len(BANDS) - 1
    assert all(a < b for a, b in pairwise(BANDS))
    bias = Q(0)
    slope = Q(0)
    n = 0
    for w, *blocks in MIX:
        assert type(w) is int and w > 0
        n += w
        used = 0
        for item in blocks:
            if type(item) is int:
                mask = item
                pos = None
            else:
                mask, pos = item
                assert type(pos) is int and pos >= 0 and not pos & ~mask
            assert 0 < mask < 1 << (len(BANDS) - 1)
            assert not mask & used
            used |= mask
            if not ((mask >> i) & (mask >> j) & 1):
                continue
            if pos is not None:
                bias += w * (1 if (pos >> i ^ pos >> j) & 1 else -1)
            else:
                d = (
                    BANDS[mask.bit_length()]
                    - BANDS[(mask & -mask).bit_length() - 1] / 4
                )
                # sqrt(2)*L/d = 3/(sqrt(8)*d), L=3/4.
                root = Q(106066, 100000)
                assert root**2 < Q(9, 8)
                alpha = Q(58, 25)
                bias -= w * alpha
                slope += w * alpha * root / d
    assert n > 0
    return (bias * D) // n, (slope * D) // n


if __name__ == "__main__":
    for i in range(9):
        print(
            i, [tuple(round(k / D, 5) for k in price_line(i, j)) for j in range(i, 9)]
        )
