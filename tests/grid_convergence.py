"""Radial-grid convergence of the reduced trispectrum zeta at high l.

    python tests/grid_convergence.py --lmax 2000 --workers 8
    python tests/grid_convergence.py --lmax 3000 --workers 8 \
        --transfer data/Tgamma_lk_camb_source_lmax2000.npz data/Tgamma_lk_camb_source_l2001_3000.npz

Transfer kernels B, dB are computed once, on the finest grid, for only the l the test
configurations use. Every coarser grid below is a subset of its nodes, so its kernels
are slices of the same arrays. zeta(l1 l2 l3 l4; L) is then evaluated on each grid
and compared with the finest. The base-grid slice is checked against the production
kernels file (--kernels) when it covers these l. With several --transfer tables, each l
is taken from the first table that has it. Run from codes_dev; outputs go to
output/grid_test_*. Not a pytest file (slow): its name avoids pytest's *_test.py pattern.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
import kernels
import trispectrum

FINE = "0:chi-500:25,chi-500:chi:1,chi:eta0:1,eta0:16000:25"
GRIDS = {                                   # name -> spec; all are subsets of FINE
    "base": config.RADIAL_GRID,             # 5 Mpc inner, 50 Mpc outer (production)
    "inner1": "0:chi-500:50,chi-500:chi:1,chi:eta0:1,eta0:16000:50",
    "outer25": "0:chi-500:25,chi-500:chi:5,chi:eta0:5,eta0:16000:25",
    "fine": FINE,
}


def configurations(lmax):
    """(name, (l1, l2, l3, l4)) with odd sum l; L runs over every allowed value.

    Near-equal l (e.g. l, l-1, l, l) are avoided: zeta vanishes there by symmetry and
    only round-off (~1e-19 of the typical value) is left, so relative errors mean nothing.
    """
    a, b, c = lmax, lmax // 2, (3 * lmax) // 4
    quads = [
        ("squeezed", (a, a - 1, 2, 2)),
        ("squeezed", (a, a - 1, 10, 10)),
        ("squeezed", (a, a - 1, 30, 32)),
        ("squeezed", (b, b + 1, 2, 2)),
        ("collapsed", (a, a - 2, c, c + 1)),
        ("collapsed", (a, a - 1, 30, 30)),
        ("equilateral", (a, a - 3, a - 7, a - 11)),
        ("equilateral", (c, c - 3, c - 7, c - 11)),
        ("equilateral", (b, b - 3, b - 7, b - 11)),
        ("spread", (a, c, b, b + 251)),
        ("mixed", (a, b, b + 1, 30)),
        ("mixed", (a, a - 100, 101, 2)),
        ("mixed", (a, c, 500, 501)),
        ("low", (2, 3, 4, 6)),
        ("low", (30, 33, 35, 37)),
        ("mid", (500, 503, 507, 511)),
    ]
    def allowed(q):                         # odd sum, in range, and some L closes both triangles
        return (sum(q) % 2 == 1 and min(q) >= 2 and max(q) <= lmax
                and max(abs(q[0] - q[1]), abs(q[2] - q[3])) <= min(q[0] + q[1], q[2] + q[3]))
    return [(n, q) for n, q in quads if allowed(q)]


def subset(x_fine, x):
    idx = np.searchsorted(x_fine, x)
    idx = np.minimum(idx, len(x_fine) - 1)
    if not np.allclose(x_fine[idx], x, rtol=0, atol=1e-9):
        raise ValueError("grid is not a subset of the fine grid")
    return idx


_TABLES = _X = None


def _init(transfers, ells):
    """Per l, the first table that has it, trimmed to those rows (T becomes a dict by l)."""
    global _TABLES, _X
    _TABLES, eta0 = {}, None
    for path in transfers:
        table = kernels.load_transfer(path)
        if eta0 is not None and abs(table["eta0"] / eta0 - 1) > 1e-8:
            raise SystemExit(f"{path}: eta0 = {table['eta0']} differs from {eta0}")
        eta0 = table["eta0"]
        rows = [l for l in ells if l in table["ells"] and l not in _TABLES]
        trimmed = dict(table, T={l: table["T"][l] for l in rows})
        _TABLES.update({l: trimmed for l in rows})
    missing = [l for l in ells if l not in _TABLES]
    if missing:
        raise SystemExit(f"no --transfer table has l = {missing}")
    _X = kernels.radial_grid(FINE, config.chi_star(), eta0)
    return eta0


def _kernel(ell):
    t = time.time()
    B, dB = kernels.transfer_kernels(_TABLES[ell], _X, [ell])
    print(f"  l = {ell}: {time.time() - t:.0f} s", flush=True)
    return ell, B[:, 0], dB[:, 0]


def fine_kernels(transfers, ells, workers, cache):
    """B, dB of shape (4, lmax+1, n_fine), filled only at ells; cached in cache."""
    eta0 = _init(transfers, ells)
    names = " + ".join(Path(t).name for t in transfers)
    have = {}
    if cache.exists():
        with np.load(cache) as f:
            if np.array_equal(f["x"], _X) and str(f["transfer_file"]) in (names, Path(transfers[0]).name):
                have = {int(l): (f["B"][:, i], f["dB"][:, i]) for i, l in enumerate(f["ells"])}
    todo = [l for l in ells if l not in have]
    print(f"{len(_X)} fine nodes; kernels for {len(todo)} l ({len(have)} cached)", flush=True)
    if todo:
        with Pool(workers, initializer=_init, initargs=(transfers, todo)) as pool:
            for ell, B, dB in pool.imap_unordered(_kernel, todo):
                have[ell] = (B, dB)
        keys = sorted(have)
        np.savez(cache, x=_X, ells=keys, transfer_file=names,
                 B=np.stack([have[l][0] for l in keys], 1), dB=np.stack([have[l][1] for l in keys], 1))
    return _X, have, eta0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lmax", type=int, default=2000)
    p.add_argument("--transfer", type=Path, nargs="+", default=[config.TRANSFER_FILE],
                   help="Delta_l(k) tables; each l from the first table that has it")
    p.add_argument("--kernels", type=Path, default=config.DATA / "kernels_lmax2000.npz",
                   help="production kernels to check the base slice against")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    confs = configurations(args.lmax)
    ells = sorted({l for _, q in confs for l in q})
    cache = ROOT / "output" / f"grid_test_kernels_lmax{args.lmax}.npz"
    x_fine, have, eta0 = fine_kernels(args.transfer, ells, args.workers, cache)

    B = np.zeros((4, args.lmax + 1, len(x_fine)))
    dB = np.zeros_like(B)
    for l, (b, db) in have.items():
        if l <= args.lmax:
            B[:, l], dB[:, l] = b, db

    chi = config.chi_star()
    base_idx = subset(x_fine, kernels.radial_grid(GRIDS["base"], chi, eta0))
    if args.kernels.exists():
        with np.load(args.kernels) as f:
            common = [l for l in ells if l <= int(f["lmax"])]
            if common and np.array_equal(f["x"], x_fine[base_idx]):
                ref = f["B"][:, common]
                diff = np.abs(B[:, common][:, :, base_idx] - ref).max() / np.abs(ref).max()
                print(f"base slice vs {args.kernels.name}: max |dB|/max|B| = {diff:.2e}")

    zetas = {}
    for name, spec in GRIDS.items():
        idx = subset(x_fine, kernels.radial_grid(spec, chi, eta0))
        model = kernels.radial_model(B[:, :, idx], dB[:, :, idx], x_fine[idx])
        prepared = trispectrum.prepare(model)
        zetas[name] = []
        for _, q in confs:
            lo, hi = max(abs(q[0] - q[1]), abs(q[2] - q[3])), min(q[0] + q[1], q[2] + q[3])
            zetas[name].append(trispectrum.zeta(model, q, np.arange(lo, hi + 1), prepared))
        print(f"grid {name}: {len(idx)} nodes", flush=True)
        del model, prepared

    print("\nmax_L |zeta_grid - zeta_fine| / max_L |zeta_fine|")
    print(f"{'config':12s} {'l1 l2 l3 l4':>22s} {'n_L':>5s}" + "".join(f"{g:>10s}" for g in GRIDS if g != "fine"))
    rows = []
    for i, (cname, q) in enumerate(confs):
        ref = zetas["fine"][i]
        errs = [np.abs(zetas[g][i] - ref).max() / np.abs(ref).max() for g in GRIDS if g != "fine"]
        rows.append(errs)
        print(f"{cname:12s} {' '.join(map(str, q)):>22s} {len(ref):5d}" + "".join(f"{e:10.2e}" for e in errs))
    out = ROOT / "output" / f"grid_test_zeta_lmax{args.lmax}.npz"
    np.savez(out, quads=np.array([q for _, q in confs]), names=[n for n, _ in confs],
             grids=list(GRIDS), specs=list(GRIDS.values()), errors=np.array(rows), coupling_g=config.COUPLING_G,
             **{f"zeta_{g}_{i}": z for g in GRIDS for i, z in enumerate(zetas[g])})
    print(f"saved {out}")


if __name__ == "__main__":
    main()
