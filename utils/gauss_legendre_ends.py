"""Gauss-Legendre nodes and weights near mu = +-1 in extended precision, for fisher_factorisable.

numpy's leggauss weights lose accuracy next to the end points: at n = 6001 (lmax = 3000) the
outermost weights are off by ~5e-7, because 1 - mu^2 is not resolved in float64. The Fisher
integrand cancels between neighbouring nodes there by up to ~1e5, so that error reaches F at
the 10% level. This script Newton-polishes the nodes with |mu| > MU_CUT in 40-digit arithmetic
(mpmath) and stores nodes and weights; fisher_factorisable.gauss_legendre substitutes them.

    python utils/gauss_legendre_ends.py --lmax 510 2000 3000

Output: data/gauss_legendre/ends_n<n>.npz with the node indices, nodes and weights (both ends).
"""
import argparse
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

MU_CUT = 0.99
DIGITS = 40


def table_path(n):
    return config.DATA / "gauss_legendre" / f"ends_n{n}.npz"


def legendre_pair(n, x):
    """P_{n-1}(x), P_n(x) by the three-term recursion."""
    p0, p1 = mp.mpf(1), x
    for k in range(1, n):
        p0, p1 = p1, ((2 * k + 1) * x * p1 - k * p0) / (k + 1)
    return p0, p1


def node_and_weight(n, x0):
    """Newton on P_n from x0, then w = 2 (1 - x^2) / (n P_{n-1})^2, all in mpmath."""
    x = mp.mpf(x0)
    for _ in range(6):
        p0, p1 = legendre_pair(n, x)
        step = p1 / (n * (p0 - x * p1) / (1 - x * x))
        x -= step
        if abs(step) < mp.mpf(10) ** (-DIGITS + 5):
            break
    p0, _ = legendre_pair(n, x)
    return x, 2 * (1 - x * x) / (n * p0) ** 2


def make(n):
    mp.mp.dps = DIGITS
    x64, _ = np.polynomial.legendre.leggauss(n)
    upper = np.flatnonzero(x64 > MU_CUT)               # the lower end follows by mu -> -mu
    x_up, w_up = [], []
    for i in upper:
        x, w = node_and_weight(n, x64[i])
        x_up.append(float(x))
        w_up.append(float(w))
    x_up, w_up = np.array(x_up), np.array(w_up)
    index = np.r_[n - 1 - upper[::-1], upper]          # leggauss nodes are symmetric and ascending
    nodes = np.r_[-x_up[::-1], x_up]
    weights = np.r_[w_up[::-1], w_up]
    path = table_path(n)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, n=n, index=index, nodes=nodes, weights=weights, mu_cut=MU_CUT, digits=DIGITS)
    w_err = np.abs(np.polynomial.legendre.leggauss(n)[1][index] / weights - 1).max()
    print(f"saved {path}: {len(index)} nodes with |mu| > {MU_CUT}; numpy weights there off by up to {w_err:.1e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lmax", type=int, nargs="+", required=True, help="Fisher lmax values (n = 2 lmax + 1)")
    for lmax in parser.parse_args().lmax:
        make(2 * lmax + 1)


if __name__ == "__main__":
    main()
