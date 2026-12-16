# Merging spectral sites at a tight equilateral triangle

**Josh Winters** · Verification materials for the manuscript

The paper asks when the three-block lower bound gives the asymptotic rank
exponent of a weighted graph tensor. Under the spectral, geometric and
continuum hypotheses of Section 2, three sites at mutual wire distance
3/4 admit a random assignment of every remaining site to one of those
three. The probability of separating each pair is at least 4/3 times its
wire distance. The construction works for every finite number of sites.

This repository lets readers reproduce the computer-assisted part of
the proof of Proposition 10 and check the finite sums in Section 8.1.

[Download the complete bundle](https://github.com/FriendMachine/research-equilateral-merge/releases/download/v1/equilateral-certificates.zip) · [Release notes](https://github.com/FriendMachine/research-equilateral-merge/releases/tag/v1)

The ZIP includes the checker, 49 certificate trees, a manifest of
decompressed hashes and the optional numerical search. GitHub's automatic
source archives include only the tracked files. Use the asset named
`equilateral-certificates.zip` for the full calculation.

## Quick start

From the directory containing the downloaded ZIP, using Python 3.10 or
later, check the archive digest and run the following commands.

```sh
echo 'f2e222cc39c02630dbf6d4036664c6b0d79c9c20a58f73d4e2ef17788965d87e  equilateral-certificates.zip' | sha256sum -c -
python3 -m zipfile -e equilateral-certificates.zip .
cd equilateral-certificates
python3 -B sign_replay.py proof
python3 -B sign_reject.py proof
```

The checker uses only the Python standard library. Verification covers
the integer calculation in Section 7 and the schedule sums in Section
8.1. The analytic argument and the underlying spectral, geometric and
continuum results require separate mathematical review.

## Scope of the calculation

The paper supplies the analytic case for two sites in range zero, the sign distribution
(Table 1) and the derivations of the inequalities used at each leaf.
The files here cover the other 44 range pairs. Five of those pairs
require an additional interval above 3/4.

A full successful replay ends with

```text
Complete replay: 49 trees, 408505 nodes, 204277 leaves, 165247 site regions
```

The replay first checks the masks and range pairs in Table 1. It also
recomputes the correlation minimum plus total weight and the two
projection sums in Section 8.1, giving 31756, 249353661 and 125051.
In rows with multiple prescribed blocks the first is read left to right.

The rejection test exercises the checker on 17 deliberately damaged
inputs. Each should print a rejection. Run either command without
optimization flags. Check the exit status of each command.

For a quick example, `python3 -B sign_replay.py proof 01 17h` runs a
partial replay. Only the full replay covers all required intervals.
The manifest lists SHA-256 digests of **decompressed** JSON lines.
For example, compare `gzip -dc proof/01.jsonl.gz | sha256sum` to the
first line of `sign-transcripts.sha256`.

## What to audit

Each stream is a binary tree in preorder. A split records a side,
an affine probe index and a pivot. A leaf records two site certificates
and the pair certificate. The checker reuses a site certificate only for
the same range and path. It reconstructs the constraints, checks the
nonnegative integer multipliers and visits both branches of each split.
Reading `sign_replay.py` alongside Sections 6 and 7 checks how the
formulae become integer inequalities. The replay does not establish
the analytic lemmas, the external spectral inputs or the other results
of the paper.

## Optional search

The separate `search/` directory contains the original numerical search.
The verifier imports none of it. A tested environment uses Python 3.13,
NumPy 2.5.5 and SciPy 1.18.1. The search uses SciPy's internal HiGHS
bindings. From the same directory, choose an unused output path and run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B search/sign_export.py new-proof
python3 -B sign_replay.py new-proof
```

For a small search append `01 17h` to both commands. Sizes and digests of
fresh trees can depend on floating point decisions. A full integer replay
is the acceptance test for a new search.

## Citation

To cite this calculation, use the version of the verification materials
that you checked. For this release cite the following work.

Josh Winters (2026). *Merging spectral sites at a tight equilateral
triangle*. Verification materials, version 1.
[FriendMachine, GitHub release v1](https://github.com/FriendMachine/research-equilateral-merge/releases/tag/v1).
