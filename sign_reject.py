"""Small rejection controls for the standard-library replay.

After sign_export.py DIRECTORY 01 17h, run sign_reject.py DIRECTORY.
"""

import gzip
import json
import sys
from copy import deepcopy
from pathlib import Path

if __package__:
    from .sign_replay import check
else:
    from sign_replay import check


def test(path):
    def get(code):
        with gzip.open(path / (code + ".jsonl.gz"), "rt") as f:
            return list(map(json.loads, f))

    def run(seq, code="17h"):
        return check((json.dumps(q) for q in seq), code)

    def reject(name, seq, code="17h"):
        try:
            run(seq, code)
        except (
            AssertionError,
            IndexError,
            KeyError,
            StopIteration,
            TypeError,
            ValueError,
        ):
            print("Rejected", name)
            return
        raise ArithmeticError("Accepted " + name)

    a = get("17h")
    b = get("01")
    run(a)
    run(b, "01")
    # The 17h root used here is a single leaf in the recorded run.
    # If subsequent exports split it, apply corruption at the first leaf.
    first = next(i for i, row in enumerate(a) if row[0] == 3 and row[3])

    def damage(name, alter):
        seq = deepcopy(a)
        alter(seq[first])
        reject(name, seq)

    damage("missing site", lambda q: q.__setitem__(1, None))
    damage("negative multiplier", lambda q: q[3].__setitem__(2, -1))
    damage("unverified assertion of infeasibility", lambda q: q.__setitem__(3, [1]))
    damage("empty shortfall argument", lambda q: q.__setitem__(3, [0]))
    damage("floating coefficient", lambda q: q[3].__setitem__(2, 1.0))
    damage("Boolean certificate type", lambda q: q[3].__setitem__(0, bool(q[3][0])))
    damage("Boolean in adaptive tag", lambda q: q[3].extend([[0, False, 0], 0]))
    damage("negative left factor", lambda q: q[3].extend([[0, -1, 0], 0]))
    damage("negative right factor", lambda q: q[3].extend([[0, 0, -1], 0]))
    damage("inapplicable chord", lambda q: q[3].extend([[2, 1, 1, 1, 0], 1]))
    damage("unknown linear form", lambda q: q[3].extend([9999, 1]))
    reject("missing last leaf", b[:-1], "01")
    reject("trailing record", b + b[:1], "01")
    reject("wrong pair", a, "07")
    reject("unknown tree", a, "00")
    reject("invalid split", [[0, 18, 0], *b], "01")
    reject("extra branch discarded", [[1, 1, 1], *b], "01")


if __name__ == "__main__":
    test(Path(sys.argv[1]))
