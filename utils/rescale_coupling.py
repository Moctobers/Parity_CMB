"""Put saved outputs at the coupling g of config.COUPLING_G, in place.

    python utils/rescale_coupling.py output/*.npz output/*_chunks/*.npz     # from codes_dev
    python utils/rescale_coupling.py --dry-run output/*.npz

zeta is linear in g, so F and F_partial scale as g^2 and snr and zeta* as g. A file's g
is its "coupling_g", or config.LEGACY_COUPLING_G (2e7) when it has none (saved before
2026-12-14). Files already at config.COUPLING_G are left alone, so running this twice
is safe; the rescaled file gets "coupling_g". Files with none of these keys (kernels,
transfer tables) are skipped. Each changed file is first copied to
<its folder>/backup_g<old g>/ unless --no-backup.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

POWER = {"F": 2, "F_partial": 2, "snr": 1}          # plus every key starting with "zeta": power 1


def power(key):
    return POWER.get(key, 1 if key.startswith("zeta") else 0)


def rescale(path, dry_run=False, backup=True):
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    if not any(power(k) for k in data):
        return f"skip   {path} (no g-dependent arrays)"
    g_old = float(data.get("coupling_g", config.LEGACY_COUPLING_G))
    if g_old == config.COUPLING_G:
        return f"ok     {path} (already g = {g_old:g})"
    ratio = config.COUPLING_G / g_old
    keys = [k for k in data if power(k)]
    if dry_run:
        return f"would  {path}: g {g_old:g} -> {config.COUPLING_G:g}, scale {', '.join(keys)}"
    if backup:
        folder = path.parent / ("backup_g" + f"{g_old:.0e}".replace("e+0", "e").replace("e+", "e"))   # backup_g2e7
        folder.mkdir(exist_ok=True)
        if not (folder / path.name).exists():
            shutil.copy2(path, folder / path.name)
    for k in keys:
        data[k] = data[k] * ratio ** power(k)
    data["coupling_g"] = np.float64(config.COUPLING_G)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **data)
    os.replace(tmp, path)
    return f"done   {path}: g {g_old:g} -> {config.COUPLING_G:g}, scaled {', '.join(keys)}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-backup", action="store_true")
    args = p.parse_args()
    for path in args.files:
        if not path.exists():                       # e.g. an unmatched glob left as text by bash
            print(f"skip   {path} (no such file)")
        elif path.suffix == ".npz" and "backup_g" not in path.parent.name:
            print(rescale(path, args.dry_run, not args.no_backup))


if __name__ == "__main__":
    main()
