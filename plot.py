"""Figures: kernels over the noise, the reduced-trispectrum ladder, and SNR curves.

    python plot.py kernels --lmax 20 --sources sw transfer [--dimensionless] [--x 13900]
    python plot.py kernels-raw --lmax 2000 [--x 13900] [--over-noise so]
    python plot.py zeta --lmax 20 --sources sw transfer [--index-range 0 400]
    python plot.py zeta --lmax 20 --sources sw transfer --order diagonal
    python plot.py snr --lmax 20 --curves direct:sw direct:transfer fisher:sw fisher:transfer
    python plot.py snr --lmax 2000 --log --curves \
        fisher:transfer=output/fisher_transfer_lmax100_base.npz+output/fisher_transfer_lmax2000.npz
    python plot.py snr --lmax 2000 --log --reverse --curves fisher:sw fisher:transfer   # SNR(l_min)
    python plot.py spectra --lmax 2000 [--experiments planck so] [--log]
    python plot.py cut-slopes --lmax 2000 [--curves fisher:transfer] [--galaxy <file>.npz@label]

"transfer" reads data/kernels_lmax<lmax>.npz (python run.py kernels --lmax <lmax>); kernels
are shown at the radial node closest to --x (default chi_*). The p = 0 leg is left out of
the kernel plot: in the SW limit it is a delta shell, not a function of l. SNR curves are
read from the run.py outputs output/<method>_<source>_lmax<lmax>.npz. Figures go to figures/,
as PDF.

cut-slopes puts the CMB reverse curves SNR(l_min) (run.py fisher --lmins) next to the galaxy
4PCF SNR(r_max) of the Parity_Template lss code, on one axis of the largest scale kept:
r_eq = pi chi_* / l_min for the CMB, r_max for the galaxies (r_min = 20 Mpc/h), with the local
slope d ln SNR / d ln r_cut beside it. r = C chi_*/l only shifts the CMB curves sideways in
log-log and leaves the slopes unchanged; C = pi here. The two cuts are of different kinds
(sharp on all four legs vs three separations only).
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
import kernels
import trispectrum
from run import load_model

COLORS = ("#2a78d6", "#eb6834", "#1baf7a")            # blue, orange, aqua
SOURCE_COLOR = {"sw": COLORS[0], "transfer": COLORS[1]}
NAME = {"sw": "analytic SW", "transfer": "CAMB transfer", "direct": "direct", "fisher": "factorisable"}
SOURCE_SHADES = {"sw": ("#0b3c78", "#2a78d6", "#8fbcef"),        # kernels-raw: p = -5, -4, -3
                 "transfer": ("#9a3a0c", "#eb6834", "#f5b183")}
SOURCE_STYLE = {"sw": dict(ls="-", marker="o", ms=15), "transfer": dict(ls="--", marker="s", ms=15, mfc="none")}
# Sign-split palette: SW in blue/purple, CAMB transfer in brown/sand-rose.
SIGN_COLOR = {("sw", +1): "#18789e", ("sw", -1): "#8a6bb0",
              ("transfer", +1): "#d94848", ("transfer", -1): "#8b5e3c"}
SIGN_NAME = {+1: r"$>0$", -1: r"$<0$"}
MORANDI = ("#2c3e66", "#8a78a8", "#9c7a5b", "#d0a5a8")   # navy, muted purple, warm taupe brown, dusty rose: l1..l4
EXPERIMENT_NAME = {"so": "SO", "planck": "Planck", "so_ilc": "SO ILC", "so_ilc_baseline": "SO ILC baseline"}
EXPERIMENT_COLOR = {"planck": COLORS[0], "so": COLORS[1], "so_ilc": COLORS[2], "so_ilc_baseline": "#8a6bb0"}
SNR_SOURCE_STYLE = {"transfer": dict(ls="--", marker="s", ms=6), "sw": dict(ls=":", marker="o", ms=6)}
# cut-slopes: galaxy 4PCF SNR files of the Parity_Template lss code, as "file.npz@label"
GALAXY_DIR = Path.home() / "Projects/Parity_Template/squeezed/lss/codes_dev/output"
GALAXY = [r"snr_euclid_halpha_hybrid22_euclid_halpha_opt_hybrid22_odd.npz@galaxy Euclid-like H$\alpha$ (opt.)"]
GALAXY_COLORS = ("darkcyan", "#8a6bb0", "#9c7a5b")
GALAXY_RMIN = 20                                     # Mpc/h, the r_min of those runs (not stored in the files)


def save(fig, name):
    path = config.FIGURES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"saved {path}")


def kernel_values(source, lmax, x_eval):
    """B, dB of shape (4, lmax+1) at the evaluation radius, and that radius."""
    if source == "sw":
        B, dB = kernels.sw_kernels(lmax, config.chi_star())
        return B[:, :, 0], dB[:, :, 0], config.chi_star()
    path = config.DATA / f"kernels_lmax{lmax}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing; make it with: python run.py kernels --lmax {lmax}")
    with np.load(path) as f:
        q = int(np.argmin(np.abs(f["x"] - x_eval)))
        return f["B"][:, :lmax + 1, q], f["dB"][:, :lmax + 1, q], float(f["x"][q])


def plot_kernels(args):
    chi, ell = config.chi_star(), np.arange(config.LMIN, args.lmax + 1)
    cl = config.total_spectrum(args.lmax)[ell]
    smooth = [i for i, p in enumerate(config.POWERS) if abs(p) > 1e-12]
    fig = plt.figure(figsize=(11.5, 5.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.13])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    values = {source: kernel_values(source, args.lmax, args.x or chi) for source in args.sources}
    where = [f"{NAME[source]} at $x = {x:.1f}$ Mpc" for source, (_, _, x) in values.items()]
    for color, i in zip(COLORS, smooth):              # colour = power, line style = source
        p = config.POWERS[i]
        scale_b, scale_db = (chi ** (p + 3), chi ** (p + 4)) if args.dimensionless else (1.0, 1.0)
        for source, (B, dB, _) in values.items():
            label = f"{NAME[source]}, $p = {p:.2f}$"
            axes[0].plot(ell, (scale_b * B[i, ell]) ** 2 / cl, color=color, label=label, **SOURCE_STYLE[source])
            axes[1].plot(ell, (scale_db * dB[i, ell]) ** 2 / cl, color=color, label=label, **SOURCE_STYLE[source])
    legend = fig.add_subplot(grid[1, :])
    legend.axis("off")
    legend.legend(*axes[0].get_legend_handles_labels(), loc="center", ncol=3, frameon=False, fontsize=10)
    unit = (r"[\chi_*^{p+3}\hat B^{p}_\ell]^2", r"[\chi_*^{p+4}\partial_x\hat B^{p}_\ell]^2") if args.dimensionless \
        else (r"[\hat B^{p}_\ell]^2", r"[\partial_x\hat B^{p}_\ell]^2")
    for ax, numerator in zip(axes, unit):
        ax.set(yscale="log", xlabel=r"$\ell$", ylabel=rf"${numerator}/(C_\ell+N_\ell)$")
        ax.xaxis.label.set_fontsize(18)
        ax.yaxis.label.set_fontsize(18)
        ax.tick_params(labelsize=18)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.grid(True, alpha=0.3)
    fig.suptitle("Kernels over the total TT variance: " + "; ".join(where), fontsize=11)
    tag = "_dimensionless" if args.dimensionless else ""
    save(fig, f"kernels_over_noise_{'_'.join(args.sources)}_lmax{args.lmax}{tag}.pdf")


def plot_kernels_raw(args):
    """|B| and |d_x B| against l at x = chi_*: analytic SW in blues, CAMB transfer in oranges.

    The transfer kernels change sign, so both panels show absolute values. In the SW limit
    d_x B = -(p+3) B / (2 chi_*) vanishes for p = -3, so that curve is left out.
    With --over-noise EXPERIMENT every curve is divided by sqrt(C_l + N_l) of that experiment,
    the per-leg weight of F = (1/24) sum |zeta|^2 / prod(C + N).
    """
    chi, ell = config.chi_star(), np.arange(config.LMIN, args.lmax + 1)
    values = {source: kernel_values(source, args.lmax, args.x or chi) for source in ("sw", "transfer")}
    sigma = np.sqrt(config.total_spectrum(args.lmax, args.over_noise)[ell]) if args.over_noise else 1.0
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), layout="constrained")
    for i, p in enumerate(config.POWERS[:3]):
        for source, (B, dB, _) in values.items():
            color, lw = SOURCE_SHADES[source][i], (1.6 if source == "sw" else 0.9)
            for ax, kernel in zip(axes, (B, dB)):
                if np.any(kernel[i, ell] != 0):
                    ax.plot(ell, np.abs(kernel[i, ell]) / sigma, color=color, lw=lw,
                            label=f"{NAME[source]}, $p = {p:.0f}$")
    over = rf"/\sqrt{{C_\ell+N^{{\rm {EXPERIMENT_NAME.get(args.over_noise, args.over_noise)}}}_\ell}}" \
        if args.over_noise else ""
    axes[0].set_ylabel(rf"$|\hat B^{{[p]}}_\ell(x)|{over}\ \ [\mathrm{{Mpc}}^{{-(p+3)}}]$", fontsize=16)
    axes[1].set_ylabel(rf"$|\partial_x \hat B^{{[p]}}_\ell(x)|{over}\ \ [\mathrm{{Mpc}}^{{-(p+4)}}]$", fontsize=16)
    for ax in axes:
        ax.set(xscale="log", yscale="log", xlabel=r"$\ell$", xlim=(config.LMIN, args.lmax))
        ax.set_xlabel(r"$\ell$", fontsize=18)
        ax.tick_params(labelsize=14, which="major")
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(fontsize=10, loc="lower left")
    tag = f"_over_noise_{args.over_noise}" if args.over_noise else ""
    save(fig, f"kernels_B_dB{tag}_sw_transfer_lmax{args.lmax}.pdf")


def ordered_ladder(model, lmax):
    """zeta over l1 < l2 < l3 < l4 <= lmax with odd sum, each with its full L range.

    Only the ordered representative is meaningful: measured over the 24 external
    permutations, |sum_pi zeta_pi| / sum_pi |zeta_pi| is 5e-16 to 1e-14, i.e. the
    permutation sum cancels to double precision. zeta is antisymmetric under the
    exchanges that relate those permutations, so the ordered assignment carries the
    signal and any sum over permutations is roundoff.
    """
    prepared, rows, values = trispectrum.prepare(model), [], []
    for quad in combinations(range(config.LMIN, lmax + 1), 4):
        l1, l2, l3, l4 = quad
        lo, hi = max(abs(l1 - l2), abs(l3 - l4)), min(l1 + l2, l3 + l4)
        if sum(quad) % 2 == 0 or lo > hi:
            continue
        L = np.arange(lo, hi + 1)
        rows += [(*quad, star) for star in L]
        values.append(trispectrum.zeta(model, quad, L, prepared))
    return np.array(rows), np.concatenate(values)


EXTERNAL_SCALE = r"$\sqrt{\ell_1^2+\ell_2^2+\ell_3^2+\ell_4^2}$"
ORDER_XLABEL = {
    "lex": r"configuration index (ordered by $\ell_1, \ell_2, \ell_3, \ell_4, \ell_*$)",
    "scale": r"configuration index (ordered by $\sqrt{\sum_i\ell_i^2}$, then $\ell_*$)",
    "diagonal": r"configuration index (ordered by $\ell_*$, then $\sqrt{\sum_i\ell_i^2}$)",
}


def kernels_path(lmax, explicit=None):
    """Kernel file for lmax: the exact one, else the smallest that reaches past it.

    run.load_model truncates B and dB to lmax, so a file built for a larger lmax
    serves a smaller figure and there is no need to rebuild kernels per lmax.
    """
    if explicit:
        return Path(explicit)
    exact = config.DATA / f"kernels_lmax{lmax}.npz"
    if exact.exists():
        return exact
    bigger = sorted((int(q.stem.removeprefix("kernels_lmax")), q)
                    for q in config.DATA.glob("kernels_lmax*.npz")
                    if q.stem.removeprefix("kernels_lmax").isdigit()
                    and int(q.stem.removeprefix("kernels_lmax")) >= lmax)
    if not bigger:
        raise SystemExit(f"{exact} is missing; make it with: python run.py kernels --lmax {lmax}")
    print(f"{exact.name} is missing; using {bigger[0][1].name} truncated to l = {lmax}")
    return bigger[0][1]


def ladder_order(configs, order):
    """Row permutation for the x axis, and the external scale sqrt(sum l_i^2).

    "lex" keeps the enumeration order (l1, l2, l3, l4, l_*). "scale" sorts by the
    external scale alone. "diagonal" blocks by the intermediate multipole l_* and
    sorts by the external scale inside each block, which is the arrangement of
    Fig. 11 of arXiv:2607.26046: the amplitude falls from block to block while
    each block ramps, so the points trace an envelope instead of scattering.
    """
    scale = np.sqrt((configs[:, :4].astype(float) ** 2).sum(axis=1))
    if order == "lex":
        return np.arange(len(configs)), scale
    # np.lexsort takes the primary key last.
    keys = (configs[:, 4], scale) if order == "scale" else (scale, configs[:, 4])
    return np.lexsort(keys), scale


def axes_fraction(ax, x, y):
    """y in axes fractions, honouring whatever scale the axis uses (here symlog)."""
    points = ax.transData.transform(np.column_stack([x, np.asarray(y, dtype=float)]))
    return ax.transAxes.inverted().transform(points)[:, 1]


def place_legend(ax, handles, labels, legend_kw):
    """Draw a legend in the emptiest corner of ax rather than over the curves."""
    probe = ax.legend(handles, labels, loc="lower right", **legend_kw)
    ax.figure.canvas.draw()
    box = probe.get_window_extent().transformed(ax.transAxes.inverted())
    probe.remove()
    return box


def symlog_ticks(linthresh, vmax, max_decades=5):
    decades = list(range(int(np.ceil(np.log10(linthresh))), int(np.floor(np.log10(vmax))) + 1))
    while len(decades) > max_decades:
        decades = decades[::2]
    return [-(10.0 ** d) for d in reversed(decades)] + [0.0] + [10.0 ** d for d in decades]


def emptiest_spot(y_frac, width, height, pad=0.015):
    """Lower-left corner (axes fractions) of a width x height box crossed by the fewest curve segments.

    y_frac has shape (n_index, n_curves), one row per configuration, evenly spread over the x axis.
    Each step from row i to i + 1 counts as the vertical interval it spans. Candidates slide along
    the bottom and the top edge; the lower-right corner wins whenever it is as empty as any other.
    """
    n = len(y_frac)
    x_mid = (np.arange(n) + 0.5) / n
    lo = np.minimum(y_frac, np.roll(y_frac, -1, axis=0))
    hi = np.maximum(y_frac, np.roll(y_frac, -1, axis=0))
    lo[-1], hi[-1] = y_frac[-1], y_frac[-1]
    w, h = width + 2 * pad, height + 2 * pad
    candidates = [(x, y) for y in (0.0, 1.0 - h) for x in np.linspace(1.0 - w, 0.0, 41)]   # lower right first

    def crossings(corner):
        x, y = corner
        inside = (x_mid >= x) & (x_mid <= x + w)
        return int(np.sum((hi[inside] >= y) & (lo[inside] <= y + h)))

    x, y = min(candidates, key=crossings)             # min keeps the first of equal counts
    return x + pad, y + pad


def plot_zeta(args):
    curves = {}
    for source in args.sources:
        path = None if source == "sw" else kernels_path(args.lmax, args.kernels)
        configs, curves[source] = ordered_ladder(load_model(source, args.lmax, path)[0], args.lmax)
    perm, scale = ladder_order(configs, args.order)
    configs, scale = configs[perm], scale[perm]
    curves = {source: z[perm] for source, z in curves.items()}

    lo, hi = args.index_range or (0, len(configs))
    index, configs, scale = np.arange(lo, hi), configs[lo:hi], scale[lo:hi]
    curves = {source: z[lo:hi] for source, z in curves.items()}
    dense = len(index) > 400

    # The external scale only earns a panel when it is what the x axis is sorted by.
    show_scale = args.order != "lex"
    # Once the x axis is sorted by a scalar, the four l_i curves become a dense band
    # that says little; the sort key and l_* carry the information instead.
    show_ells = args.ell_panel == "on" or (args.ell_panel == "auto" and not show_scale)
    heights = [3, 1] + ([1] if show_scale else []) + ([1.8] if show_ells else [])
    fig, axes = plt.subplots(len(heights), 1,
                             figsize=(max(11.0, min(18.0, 9.0 + len(index) / 1600)),
                                      2.2 * sum(heights) / 1.4),
                             sharex=True, gridspec_kw={"height_ratios": heights},
                             constrained_layout=True)
    peak = max(np.abs(z).max() for z in curves.values())
    if args.style == "line":
        for source, z in curves.items():              # later sources are drawn on top
            style = dict(SOURCE_STYLE[source], marker=None if dense else SOURCE_STYLE[source]["marker"])
            axes[0].plot(index, z, color=SOURCE_COLOR[source], lw=0.9 if dense else 1.4,
                         alpha=0.8 if dense else 1.0, label=NAME[source], **style)
    else:
        # One scatter per (source, sign): on a symlog axis the sign is already in the
        # vertical position, but colouring by it makes the two branches separable where
        # they overlap, and shows at a glance which configurations flip.
        size = 4.5 if len(index) > 5000 else (9.0 if dense else 20.0)
        for source, z in curves.items():
            for sign in (+1, -1):
                m = np.sign(z) == sign
                if not m.any():
                    continue
                axes[0].scatter(index[m], z[m], s=size, linewidths=0, alpha=0.75 if dense else 0.9,
                                color=SIGN_COLOR[(source, sign)],
                                label=f"{NAME[source]} {SIGN_NAME[sign]}")
            if args.style == "both":
                axes[0].plot(index, z, color=SIGN_COLOR[(source, +1)], lw=0.4, alpha=0.35, zorder=0)
    axes[0].set_yscale("symlog", linthresh=peak * 1e-6)
    axes[0].set_yticks(symlog_ticks(peak * 1e-6, peak))
    axes[0].set_ylim(-4 * peak, 4 * peak)
    axes[0].axhline(0.0, color="0.6", lw=0.8)
    axes[0].set_ylabel(r"$\zeta^{\ell_1\ell_2}_{\ell_3\ell_4}(\ell_*)$", fontsize=20)
    fig.suptitle(rf"Reduced trispectrum, $\ell_1<\ell_2<\ell_3<\ell_4\leq{args.lmax}$, odd $\sum\ell$",
                 fontsize=20)

    step = dict(lw=0.7 if dense else 1.2, drawstyle="default" if dense else "steps-mid")
    axes[1].plot(index, configs[:, 4], color="#6a8694", alpha=0.57, **step)   # l_*
    axes[1].set_ylabel(r"$\ell_*$", fontsize=20)
    axes[1].set_ylim(0, int(configs[:, 4].max()) + 1)
    if show_scale:
        axes[2].plot(index, scale, color="#37474f", **step)
        axes[2].set_ylabel(EXTERNAL_SCALE, fontsize=18)
        axes[2].set_ylim(0, scale.max() * 1.05)
    bottom = axes[-1] if show_ells else None
    if show_ells:                                     # l1 < l2 < l3 < l4 never cross, so one panel holds all four
        for column, color in enumerate(MORANDI):
            bottom.plot(index, configs[:, column], color=color, label=rf"$\ell_{column + 1}$",
                        **dict(step, lw=step["lw"] + 0.4))
        bottom.set_ylabel(r"$\ell_1,\dots,\ell_4$", fontsize=20)
        bottom.set_ylim(config.LMIN - 1, args.lmax + 1)
    for ax in axes[1:]:
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=16)                  # default 10
    axes[-1].set_xlabel(ORDER_XLABEL[args.order], fontsize=20)
    axes[-1].set_xlim(index[0] - 0.5, index[-1] + 0.5)

    # Both legends go in the emptiest corner of their own panel.
    source_kw = dict(ncol=len(curves), fontsize=16 if args.style == "line" else 12,
                     handlelength=1.8, framealpha=0.9, edgecolor="0.8")
    if args.style != "line":
        # The plotted dots are deliberately small; the legend keys are not data, so
        # scale them up to be readable on their own.
        source_kw["markerscale"] = 4.5
    box = place_legend(axes[0], *axes[0].get_legend_handles_labels(), source_kw)
    y_frac = np.column_stack([axes_fraction(axes[0], index, z) for z in curves.values()])
    x0, y0 = emptiest_spot(y_frac, box.width, box.height)
    axes[0].legend(loc="lower left", bbox_to_anchor=(x0, y0), borderaxespad=0.0, **source_kw)

    if show_ells:
        ell_kw = dict(ncol=2, fontsize=16, handlelength=1.5, framealpha=0.9, edgecolor="0.8")
        box = place_legend(bottom, *bottom.get_legend_handles_labels(), ell_kw)
        y_frac = (configs[:, :4] - bottom.get_ylim()[0]) / np.diff(bottom.get_ylim())
        x0, y0 = emptiest_spot(y_frac, box.width, box.height)
        bottom.legend(loc="lower left", bbox_to_anchor=(x0, y0), borderaxespad=0.0, **ell_kw)

    tag = f"_idx{lo}-{hi}" if args.index_range else ""
    tag += "" if args.order == "lex" else f"_{args.order}"
    tag += "" if args.style == "line" else f"_{args.style}"
    # The l_i panel changes the figure, so it has to change the name too, or a
    # forced-on run overwrites the auto one.
    tag += "_ells" if (show_ells and args.ell_panel == "on" and show_scale) else ""
    save(fig, f"zeta_ladder_{'_'.join(args.sources)}_lmax{args.lmax}{tag}.pdf")


def snr_curve(curve, lmax, reverse=False):
    """One SNR curve from "method:source[=a.npz+b.npz][@label]".

    Without files: output/<method>_<source>_<config.EXPERIMENT>_lmax<lmax>.npz. With files: their points
    joined (a later file wins at a shared L). The experiment comes from the files ("experiment", stored
    since 2026-11-20; older files are taken as config.EXPERIMENT). Returns a dict for plot_snr.
    """
    curve, _, label = curve.partition("@")
    spec, _, files = curve.partition("=")
    method, source = spec.split(":")
    paths = [Path(p) for p in files.split("+")] if files else \
        [config.OUTPUT / f"{method}_{source}_{config.EXPERIMENT}_lmax{lmax}{'_reverse' if reverse else ''}.npz"]
    points, f_sky, grids, experiments = {}, set(), set(), set()
    for path in paths:
        if not path.exists():
            raise SystemExit(f"{path} is missing; make it with: python run.py {method} --source {source} "
                             f"--lmax {lmax}")
        with np.load(path) as f:
            # SNR is linear in g: put every file at config.COUPLING_G (files without coupling_g are legacy)
            scale = config.COUPLING_G / float(f["coupling_g"] if "coupling_g" in f.files
                                              else config.LEGACY_COUPLING_G)
            points.update(zip(f["L"].tolist(), (f["snr"] * scale).tolist()))
            f_sky.add(float(f["f_sky"]))
            grids.add(str(f["grid_spec"]))
            experiments.add(str(f["experiment"]) if "experiment" in f.files else config.EXPERIMENT)
    if len(f_sky) > 1 or len(grids) > 1 or len(experiments) > 1:
        raise SystemExit(f"{curve}: the files differ in f_sky {sorted(f_sky)}, radial grid {sorted(grids)} "
                         f"or experiment {sorted(experiments)}")
    L = np.array(sorted(points))
    experiment = experiments.pop()
    return dict(method=method, source=source, experiment=experiment, f_sky=f_sky.pop(), L=L,
                snr=np.array([points[ell] for ell in L]),
                label=label or f"{NAME[method]}, {NAME[source]}, {EXPERIMENT_NAME.get(experiment, experiment)}")


def plot_snr(args):
    fig, ax = plt.subplots(figsize=(9.0, 6.0), constrained_layout=True)
    curves = [snr_curve(curve, args.lmax, args.reverse) for curve in args.curves]
    if args.coupling:                                 # SNR is linear in g: rescale from config.COUPLING_G
        for c in curves:
            c["snr"] = c["snr"] * (args.coupling / config.COUPLING_G)
    if args.l_from:                                   # drop the points below a given L, per curve
        if len(args.l_from) not in (1, len(curves)):
            raise SystemExit(f"--l-from takes one value or one per curve ({len(curves)})")
        for k, c in enumerate(curves):
            keep = c["L"] >= args.l_from[k % len(args.l_from)]
            c["L"], c["snr"] = c["L"][keep], c["snr"][keep]
    labels = [c["label"] for c in curves]
    if len(set(labels)) < len(labels):
        raise SystemExit(f"two curves have the same label {labels}; give one a label with @...")
    one_f_sky = len({c["f_sky"] for c in curves}) == 1
    for name in ("ls", "markers", "fill"):
        given = getattr(args, name)
        if given and len(given) not in (1, len(curves)):
            raise SystemExit(f"--{name} takes one value or one per curve ({len(curves)})")
    for k, c in enumerate(curves):
        # colour = experiment, line and marker = source; factorisable open markers, direct filled
        style = dict(SNR_SOURCE_STYLE[c["source"]], mfc="none" if c["method"] == "fisher" else None)
        if args.ls:
            style["ls"] = args.ls[k % len(args.ls)]
        if args.markers:
            style["marker"] = args.markers[k % len(args.markers)]
        if args.fill:
            style["mfc"] = None if args.fill[k % len(args.fill)] == "full" else "none"
        label = c["label"] if one_f_sky else rf"{c['label']} ($f_{{\rm sky}} = {c['f_sky']:g}$)"
        color = EXPERIMENT_COLOR.get(c["experiment"], "0.3")
        if args.split and int(args.split[1]) == k:    # another line style for L <= x, joined at the
            x = float(args.split[0])                  # log-log interpolated point (no marker there)
            y = float(np.exp(np.interp(np.log(x), np.log(c["L"]), np.log(c["snr"]))))
            low, high = c["L"] < x, c["L"] > x
            L_low, s_low = np.r_[c["L"][low], x], np.r_[c["snr"][low], y]
            L_high, s_high = np.r_[x, c["L"][high]], np.r_[y, c["snr"][high]]
            ax.plot(L_low, s_low, color=color, **dict(style, ls=args.split[2]),
                    markevery=list(range(len(L_low) - 1)))
            ax.plot(L_high, s_high, color=color, label=label, **style, markevery=list(range(1, len(L_high))))
        else:
            ax.plot(c["L"], c["snr"], color=color, label=label, **style)
    cut = r"\ell_{\min}" if args.reverse else r"\ell_{\max}"   # reverse: legs in l_min..lmax
    ax.set_xlabel(rf"${cut}$", fontsize=15)
    ax.tick_params(labelsize=11)
    ax.set_ylabel(args.ylabel or rf"cumulative SNR$({cut})$", fontsize=14)
    sky = rf"$f_{{\rm sky}} = {curves[0]['f_sky']:g}$, " if one_f_sky else ""
    band = rf", $\ell_{{\max}} = {args.lmax}$" if args.reverse else ""
    mantissa, exponent = f"{args.coupling or config.COUPLING_G:.0e}".split("e")
    times = "" if mantissa == "1" else mantissa + r" \times "
    g = rf", $g = {times}10^{{{int(exponent)}}}$" if args.coupling else ""
    ax.set_title(args.title if args.title is not None
                 else rf"Parity-odd squeezed template, {sky}$C_\ell+N_\ell$ noise{band}{g}")
    def per_line(values, k, default):                 # one value for all lines, or one per line
        return values[k % len(values)] if values else default
    for k, x in enumerate(args.vline or ()):
        label = per_line(args.vline_label, k, None)
        ax.axvline(x, color=per_line(args.vline_color, k, "0.35"), ls=per_line(args.vline_ls, k, "-."),
                   lw=1.2, zorder=0, label=label.format(x=x) if label else None)
    if args.mark:                                     # a point on one curve, log-log interpolated between its samples
        x, k = float(args.mark[0]), int(args.mark[1])
        L, snr = curves[k]["L"], curves[k]["snr"]
        y = float(np.exp(np.interp(np.log(x), np.log(L), np.log(snr))))
        ax.plot([x], [y], ls="none", marker=args.mark_marker, ms=args.mark_size, color=args.mark_color,
                mec="white", mew=0.8, zorder=5, label=args.mark_label)
        print(f"mark at l = {x:g} on curve {k} ({curves[k]['label']}): SNR = {y:.4g} (log-log interpolated)")
    if args.log:
        ax.set(xscale="log", yscale="log")
        ax.grid(True, which="both", alpha=0.25)
    else:
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left" if args.reverse else "upper left", fontsize=11)
    save(fig, f"snr_lmax{args.lmax}{'_reverse' if args.reverse else ''}{'_log' if args.log else ''}{args.tag}.pdf")


def plot_spectra(args):
    """C_l + N_l (solid) and N_l (dashed) of each experiment, as D_l = l(l+1)/(2 pi) T_CMB^2 in uK^2."""
    ell = np.arange(config.LMIN, args.lmax + 1)
    to_dl = ell * (ell + 1) / (2 * np.pi) * config.T_CMB_UK ** 2
    fig, ax = plt.subplots(figsize=(9.0, 6.0), constrained_layout=True)
    for experiment in args.experiments:
        color, name = EXPERIMENT_COLOR[experiment], EXPERIMENT_NAME.get(experiment, experiment)
        total = config.total_spectrum(args.lmax, experiment)[ell]
        noise = config.noise_tt(args.lmax, experiment)[ell]
        ax.plot(ell, to_dl * total, color=color, ls="-", label=rf"{name}: $C_\ell+N_\ell$")
        ax.plot(ell, to_dl * noise, color=color, ls="--", label=rf"{name}: $N_\ell$")
    ax.set_xlabel(r"$\ell$", fontsize=15)
    ax.set_ylabel(r"$\ell(\ell+1)\,C_\ell/2\pi\ [\mu{\rm K}^2]$", fontsize=14)
    ax.set_yscale("log")
    if args.log:
        ax.set_xscale("log")
    ax.set_xlim(config.LMIN, args.lmax)
    ax.set_ylim(1e-2, None)                           # keeps the SO noise in view; N_l -> 0 as l^2 at low l
    ax.tick_params(labelsize=11)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=11)
    ax.set_title(r"TT spectrum and beam-deconvolved noise")
    save(fig, f"spectra_{'_'.join(args.experiments)}_lmax{args.lmax}{'_log' if args.log else ''}.pdf")


def nbodykit_style(path=None):
    """nbodykit's notebook style: the given file, else the installed package's, else notebook.mplstyle here."""
    if path:
        return str(path)
    try:
        import nbodykit
        return str(Path(nbodykit.__file__).parent / "style" / "notebook.mplstyle")
    except ImportError:
        return str(Path(__file__).with_name("notebook.mplstyle"))


def galaxy_curve(spec, directory):
    """Galaxy 4PCF SNR(r_max) from "file.npz[@label]"; a relative file is looked up in directory."""
    name, _, label = spec.partition("@")
    path = Path(name) if Path(name).is_absolute() else Path(directory) / name
    if not path.exists():
        raise SystemExit(f"{path} is missing")
    with np.load(path, allow_pickle=True) as f:
        cut = str(f["cut"]) if "cut" in f.files else "rmax"          # older snr.py outputs: r_max cut only
        if float(f["g_minus"]) != config.COUPLING_G or cut != "rmax":
            raise SystemExit(f"{path}: needs an r_max cut at g_- = {config.COUPLING_G:g}, "
                             f"has {cut} at {float(f['g_minus']):g}")
        return dict(r=np.asarray(f["edge"], float), snr=np.asarray(f["snr"], float), label=label or path.stem)


def local_slope(r, snr):
    """d ln SNR / d ln r between neighbouring points, at their geometric mean."""
    o = np.argsort(r)
    r, snr = r[o], snr[o]
    return np.sqrt(r[1:] * r[:-1]), np.diff(np.log(snr)) / np.diff(np.log(r))


def plot_cut_slopes(args):
    """(a) SNR against the largest scale kept, CMB (r_eq = pi chi_*/l_min) and galaxy (r_max);
    (b) its local slope. See the module docstring."""
    chi = config.chi_star() * config.H0 / 100        # Mpc -> Mpc/h
    to_r = lambda x: np.pi * chi / np.maximum(x, 1e-30)   # l_min <-> r_eq, its own inverse
    cmb = [snr_curve(curve, args.lmax, reverse=True) for curve in args.curves]
    galaxies = [galaxy_curve(spec, args.galaxy_dir) for spec in args.galaxy]
    r_left = 90.0                                    # left edge of the r axis [Mpc/h]
    with plt.style.context(nbodykit_style(args.mplstyle)):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 6.5), constrained_layout=True)
        for curve, c in zip(args.curves, cmb):
            r = to_r(c["L"].astype(float))
            # only the points on the axis: a line to one beyond an edge would run off it, clipped
            keep = (r >= r_left) & (r <= args.r_max * 1.001)
            label = c["label"] if "@" in curve else (
                rf"CMB {EXPERIMENT_NAME.get(c['experiment'], c['experiment'])}, "
                rf"$\ell_{{\rm max}} = {args.lmax}$ ($f_{{\rm sky}}={c['f_sky']:g}$)")
            style = dict(ls="-", marker=SNR_SOURCE_STYLE[c["source"]]["marker"], mfc="none", mew=2, ms=8,
                         color=EXPERIMENT_COLOR.get(c["experiment"], "0.3"), label=label)
            ax.plot(r[keep], c["snr"][keep], **style)
            bx.plot(*local_slope(r[keep], c["snr"][keep]), **style)
        for g, color in zip(galaxies, GALAXY_COLORS * len(galaxies)):
            style = dict(ls="-", marker="o", ms=8, color=color)
            ax.plot(g["r"], g["snr"], label=rf"{g['label']}, $r_{{\min}}={GALAXY_RMIN}$", **style)
            bx.plot(*local_slope(g["r"], g["snr"]), label=g["label"], **style)

        for x in (ax, bx):
            x.set_xscale("log")
            x.axvspan(1000, args.r_max, color="0.9", zorder=0)
            x.set_xlim(r_left, args.r_max)
            x.set_xlabel(r"large scale cut  [Mpc/$h$]")
            x.grid(True, which="major")
            x.secondary_xaxis("top", functions=(to_r, to_r)).set_xlabel(r"$\ell_{\rm min}$", fontsize=16)
        ax.text(1100, 25, "beyond galaxy surveys", color="0.4", va="top", fontsize=13)
        bx.text(1100, 0.78, "beyond galaxy surveys", color="0.4", va="top", fontsize=13,
                transform=bx.get_xaxis_transform())  # y in axes fraction: below the legend whatever the y range
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1e2)
        ax.set_ylabel("SNR")
        ax.legend(loc="lower right", fontsize=14)
        bx.set_ylabel(r"$d\ln{\rm SNR}/d\ln r_{\rm cut}$")
        bx.set_ylim(0, 3.0)
        bx.legend(loc="upper right", fontsize=14)
        print(f"chi_* = {chi:.1f} Mpc/h")
        save(fig, f"snr_cut_cmb_vs_galaxy{args.tag}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure", choices=("kernels", "kernels-raw", "zeta", "snr", "spectra", "cut-slopes"))
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--sources", nargs="+", choices=("sw", "transfer"), default=["sw"])
    parser.add_argument("--curves", nargs="+",
                        help="snr, cut-slopes: method:source pairs, method in {direct, fisher}; "
                             "method:source=a.npz+b.npz joins the points of several runs into one curve; a final "
                             "@text sets the label (default: direct:sw fisher:sw; cut-slopes: fisher:transfer, "
                             "read as a reverse curve)")
    parser.add_argument("--galaxy", nargs="+", default=GALAXY,
                        help="cut-slopes: galaxy SNR files, as file.npz[@label]; relative names are in --galaxy-dir")
    parser.add_argument("--galaxy-dir", type=Path, default=GALAXY_DIR, help="cut-slopes: folder of the galaxy files")
    parser.add_argument("--r-max", type=float, default=2.0e4, help="cut-slopes: right edge of the r axis [Mpc/h]")
    parser.add_argument("--mplstyle", help="cut-slopes: matplotlib style file (default: nbodykit notebook style)")
    parser.add_argument("--experiments", nargs="+", choices=tuple(config.EXPERIMENTS), default=["planck", "so"],
                        help="spectra: experiments to show")
    parser.add_argument("--reverse", action="store_true",
                        help="snr: reverse curves SNR(l_min) at fixed lmax (run.py fisher --lmins)")
    parser.add_argument("--ls", nargs="+", help="snr: line style for every curve, or one per curve (default: by source)")
    parser.add_argument("--markers", nargs="+", help="snr: marker for every curve, or one per curve (default: by source)")
    parser.add_argument("--fill", nargs="+", choices=("full", "none"),
                        help="snr: filled or open markers, for every curve or one per curve (default: open for fisher)")
    parser.add_argument("--coupling", type=float,
                        help="snr: show SNR at this coupling g (SNR is linear in g; the runs use config.COUPLING_G)")
    parser.add_argument("--l-from", type=int, nargs="+",
                        help="snr: show only points with L >= this, for every curve or one per curve")
    parser.add_argument("--ylabel", help="snr: y-axis label (default: cumulative SNR(l_min or l_max))")
    parser.add_argument("--vline", type=float, nargs="+", help="snr: vertical reference lines at these l")
    parser.add_argument("--vline-label", nargs="+",
                        help="snr: legend text of the vertical lines, one or one per line; {x} is the l")
    parser.add_argument("--vline-ls", nargs="+", help="snr: line style of the vertical lines (default dashdot)")
    parser.add_argument("--vline-color", nargs="+", help="snr: colour of the vertical lines (default 0.35)")
    parser.add_argument("--split", nargs=3, metavar=("L", "CURVE", "LS"),
                        help="snr: draw curve number CURVE (0-based) with line style LS for l <= L")
    parser.add_argument("--mark", nargs=2, metavar=("L", "CURVE"),
                        help="snr: marker at l = L on curve number CURVE (0-based), interpolated in log-log")
    parser.add_argument("--mark-marker", default="*", help="snr: marker of --mark (default star)")
    parser.add_argument("--mark-color", default="#800000", help="snr: colour of --mark (default maroon)")
    parser.add_argument("--mark-size", type=float, default=11, help="snr: marker size of --mark (curves use 6)")
    parser.add_argument("--mark-label", help="snr: legend text of --mark (default: not in the legend)")
    parser.add_argument("--title", help="snr: figure title (default: template, f_sky and noise; \"\" for none)")
    parser.add_argument("--tag", default="", help="snr, cut-slopes: suffix of the figure name, e.g. _main")
    parser.add_argument("--log", action="store_true", help="snr: log-log axes; spectra: log ell axis")
    parser.add_argument("--dimensionless", action="store_true", help="kernels: scale B by chi*^(p+3)")
    parser.add_argument("--x", type=float, help="kernels, kernels-raw: radius in Mpc for the transfer kernels")
    parser.add_argument("--over-noise", choices=tuple(config.EXPERIMENTS),
                        help="kernels-raw: divide by sqrt(C_l + N_l) of this experiment")
    parser.add_argument("--index-range", type=int, nargs=2, metavar=("LO", "HI"), help="zeta: index window")
    parser.add_argument("--order", choices=("lex", "scale", "diagonal"), default="lex",
                        help="zeta: x-axis ordering. lex keeps (l1, l2, l3, l4, l_*); scale sorts by "
                             "sqrt(sum l_i^2); diagonal blocks by l_* then sorts by sqrt(sum l_i^2), "
                             "as in Fig. 11 of arXiv:2607.26046")
    parser.add_argument("--style", choices=("line", "points", "both"), default="line",
                        help="zeta: top panel as lines, as points coloured by sign, or both")
    parser.add_argument("--kernels", help="zeta: transfer-kernel .npz to use instead of the default "
                                          "data/kernels_lmax<lmax>.npz")
    parser.add_argument("--ell-panel", choices=("auto", "on", "off"), default="auto",
                        help="zeta: show the l1..l4 panel. auto keeps it only for --order lex")
    args = parser.parse_args()
    if args.curves is None:
        args.curves = ["fisher:transfer"] if args.figure == "cut-slopes" else ["direct:sw", "fisher:sw"]
    {"kernels": plot_kernels, "kernels-raw": plot_kernels_raw, "zeta": plot_zeta, "snr": plot_snr,
     "spectra": plot_spectra, "cut-slopes": plot_cut_slopes}[args.figure](args)


if __name__ == "__main__":
    main()
