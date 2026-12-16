"""Small integer checker for affine certificates.

The only variables are in [-1,1]. Each row G has a last, constant
coordinate. It asserts G @ (x,1) >= 0 with scale D. If H is a target
to upper bound, every nonnegative integer vector c gives the bound

  H @ (x,1) <= (H + c @ G / W) @ (x,1) <= (constant + L1 norm).

Nothing returned by the floating solver is accepted without this check.
"""

import numpy as np
from scipy.optimize._highspy import _core as hp
from scipy.sparse import csr_matrix

D = 12_600_000
W = 100_000_000
MAX = 2**63 - 1


def check_mode():
    if not __debug__:
        raise RuntimeError("Enable assertions for the integer checks")


def relax(nums, divisor):
    """Integer majorant after coefficient rounding, variable dimension at most 36."""
    assert type(divisor) is int and 0 < divisor <= 10**13
    assert nums.dtype == np.int64 and nums.shape[-1] <= 37
    assert nums.max() < MAX // 2 and nums.min() > -MAX // 2
    v = (nums + divisor // 2) // divisor
    rem = nums - v * divisor
    excess = abs(rem[..., :-1]).sum(axis=-1) + rem[..., -1]
    v[..., -1] += -((-excess) // divisor)
    return v


def bound(H, G, c):
    """In scale D. The empty certificate is legitimate."""
    assert G.ndim == 2 and G.shape[1] == len(H) and H.ndim == c.ndim == 1
    assert len(c) == len(G) and G.dtype == H.dtype == c.dtype == np.int64
    assert len(c) <= 100_000 and len(H) <= 37 and c.max(initial=0) <= 10**12
    assert c.min(initial=0) >= 0
    # Prove each dot product fits. Use Python ints if the weights are large.
    v = max(int(H.max()), -int(H.min()))
    m = max(int(G.max(initial=0)), -int(G.min(initial=0)))
    if W * v + int(c.sum()) * m <= MAX:
        result = H * W + c @ G
    else:
        result = H.astype(object) * W + c.astype(object) @ G.astype(object)
    a = result.tolist()
    assert all(type(x) is int for x in a)
    top = a[-1] + sum(abs(x) for x in a[:-1])
    return -((-top) // W)


def integer_proof(H, G, weights):
    indices = np.flatnonzero(weights > 0)
    if np.max(weights, initial=0.0) > 9000.0:
        indices = indices[weights[indices] <= 9000.0]
    c = np.rint(W * weights[indices]).astype(np.int64)
    return bound(H, G[indices], c)


class Oracle:
    def __init__(self, G):
        check_mode()
        self.n = n = G.shape[1] - 1
        self.indices = np.arange(n, dtype=np.int32)
        self.lp = h = hp._Highs()
        for key, v in [
            ("output_flag", False),
            ("presolve", "off"),
            ("threads", 1),
            ("solver", "simplex"),
            ("primal_feasibility_tolerance", 1.0e-8),
            ("dual_feasibility_tolerance", 1.0e-8),
        ]:
            h.setOptionValue(key, v)
        h.addCols(
            n, np.zeros(n), np.full(n, -1.000001), np.full(n, 1.000001), 0, [], [], []
        )
        self.blocks = []
        self.add(G)
        self.cost = None

    def add(self, G):
        assert G.ndim == 2 and G.shape[1] == self.n + 1 and G.dtype == np.int64
        self.blocks.append(G)
        T = csr_matrix(G[:, :-1] / D)
        m = len(G)
        s = self.lp.addRows(
            m,
            -G[:, -1].astype(float) / D,
            np.full(m, 1.0e30),
            T.nnz,
            T.indptr,
            T.indices,
            T.data,
        )
        if s == hp.HighsStatus.kError:
            raise ArithmeticError("Could not add rows")

    def matrix(self):
        if len(self.blocks) > 1:
            self.blocks = [np.vstack(self.blocks)]
        return self.blocks[0]

    def trial(self, H, strict=True):
        """Return None only for a verified contradiction. Value is in D units.

        With strict=False, a positive value may be a search heuristic.
        """
        h = self.lp
        if H is not self.cost:
            self.cost = H
            h.changeColsCost(self.n, self.indices, -H[:-1].astype(float) / D)
        h.run()
        status = h.getModelStatus()
        if status == hp.HighsModelStatus.kInfeasible:
            _, ok, ray = h.getDualRay()
            if ok and ray.max() > 0:
                ray = ray * (512.0 / ray.max())
                if integer_proof(H * 0, self.matrix(), ray) < 0:
                    return None, None
            raise ArithmeticError("Infeasibility certificate failed")
        if status != hp.HighsModelStatus.kOptimal:
            raise ArithmeticError(status)
        sol = h.getSolution()
        pt = np.empty(self.n + 1)
        pt[: self.n] = sol.col_value
        pt[-1] = 1.0
        if not strict and H @ pt > 1.0:
            return max(1, round(H @ pt)), pt
        value = integer_proof(H, self.matrix(), np.array(sol.row_dual))
        return value, pt


def self_test():
    check_mode()
    i, j, e = np.eye(3, dtype=np.int64)
    G = np.stack([e - i, e + i, e - j, e + j, e - 2 * i - 3 * j, e + 5 * j]) * D
    oracle = Oracle(G)
    result, _ = oracle.trial((2 * i + j) * D)
    assert result == 7 * D // 5
    oracle.add(np.array([2 * i - 3 * e]) * D)
    assert oracle.trial(D * i) == (None, None)
    nums = np.array([-13, -22, 33], dtype=np.int64)
    ans = relax(nums, 6)
    for a in (-1, 1):
        for b in (-1, 1):
            pt = np.array([a, b, 1])
            assert (6 * ans - nums) @ pt >= 0
    # Exercise arbitrary-size fallback, far outside typical coefficients.
    x = np.array([[10**17, 0], [1, -(10**16)]], dtype=np.int64)
    y = np.array([10**12, 10**12], dtype=np.int64)
    assert (
        bound(np.array([0, 0], dtype=np.int64), x, y) == (10**17 + 1 - 10**16) * 10**4
    )
    print("Small primal, dual, infeasibility and rounding checks passed")


if __name__ == "__main__":
    self_test()
