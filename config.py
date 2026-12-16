"""Parameters and conventions for the parity-odd CMB trispectrum.

Units: distances in Mpc, wavenumbers in Mpc^-1, spectra in (Delta T / T)^2.
"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
OUTPUT = Path(__file__).parent / "output"
FIGURES = Path(__file__).parent / "figures"
CL_TT_FILE = DATA / "Cl_TT.npy"                    # lensed C_ell^TT, starts at ell = 2; ell <= 2000
CL_TT_FILE_LMAX3000 = DATA / "Cl_TT_lmax3000.npy"  # same, to ell = 3000 (CAMB to lmax 3000: within 3e-4 below 2000)
CHI_STAR_FILE = DATA / "chi_star.npy"
TRANSFER_FILE = DATA / "Tgamma_lk_camb_source_lmax2000.npz"  # Delta_ell(k) from CAMB T_source

# Planck 2018 cosmology
H0, OMBH2, OMCH2, TAU = 67.32117, 0.0223828, 0.1201075, 0.05430842
# n_s = 1 throughout: the template (powers, amplitude) and the CAMB sky (C_l). Delta_l(k) does not depend on n_s.
A_S, N_S, K_PIVOT = 2.1e-9, 1.0, 0.05

# Template powers p_a = (alpha, beta, gamma) - 4 + n_s, plus the physical p = 0 leg. The template
# uses a scale-invariant spectrum: p_a = (-5, -4, -3) and no k_pivot factor in the amplitude.
ALPHA, BETA, GAMMA = -2.0, -1.0, 0.0
POWERS = (ALPHA - 4 + N_S, BETA - 4 + N_S, GAMMA - 4 + N_S, 0.0)
COUPLING_G = 1e6               # template coupling g; every SNR output stores it as "coupling_g"
LEGACY_COUPLING_G = 2e7        # g of outputs saved before 2026-12-14, which have no "coupling_g"

# Instrument. Each channel: N_ell = (Delta_T / T_CMB)^2 exp(ell^2 / ell_b^2), ell_b = sqrt(8 ln 2) / theta_FWHM,
# white noise; channels are combined by inverse variance. Or an ILC noise file (ilc_file). Choose the experiment
# here (or run.py --experiment).
T_CMB_UK = 2.7255e6
EXPERIMENT = "so"
EXPERIMENTS = {
    # Idealised SO-goal-like LAT: one effective channel, no atmospheric 1/f noise, no foregrounds.
    "so": dict(channels=((5.0, 1.5),), f_sky=0.4),
    # Planck 2018, 100 / 143 / 217 GHz (Planck 2018 I, Table 4: 1.29 / 0.55 / 0.78 uK deg;
    # beams 9.66' / 7.22' / 4.90'), as (uK arcmin, FWHM arcmin); white noise.
    "planck": dict(channels=((77.4, 9.66), (33.0, 7.22), (46.8, 4.90)), f_sky=0.7),
    # SO LAT after component separation (so_noise_models v3.1.0, LAT_comp_sep_noise, atmosphere v1):
    # standard ILC (Deproj-0) N_ell for ell >= 40, with residual foregrounds; Planck white noise below 40.
    "so_ilc": dict(ilc_file="SO_LAT_Nell_T_atmv1_goal_fsky0p4_ILC_CMB.txt", below="planck", f_sky=0.4),
    "so_ilc_baseline": dict(ilc_file="SO_LAT_Nell_T_atmv1_baseline_fsky0p4_ILC_CMB.txt", below="planck", f_sky=0.4),
}
SO_NOISE_DIR = DATA / "so_noise"
F_SKY = EXPERIMENTS[EXPERIMENT]["f_sky"]
LMIN = 2

# Radial grid as "start:stop:step" segments in Mpc. "chi" and "eta0" stand for
# the recombination distance and the conformal horizon. Segment ends are nodes.
SMITH_GRID = "0:chi:50,chi:eta0:5,eta0:16000:50"           # Smith et al. (2015) App. D
RADIAL_GRID = "0:chi-500:50,chi-500:chi:5,chi:eta0:5,eta0:16000:50"

# CAMB T_source line-of-sight transfer (Smith et al. 2015, App. D):
# Delta k = min(epsilon k, kappa0); k limits quoted as k * eta0; uniform eta grid.
TRANSFER_K_ETA_MIN = 0.01
TRANSFER_K_ETA_MAX = 7500.0   # 2.5 l_max (CAMB's k_eta_fac); the l_max = 2000 table used 5000
TRANSFER_KAPPA0 = 3.0e-5
TRANSFER_K_EPSILON = 2.0e-3
TRANSFER_DELTA_ETA = 0.5
TRANSFER_K_BLOCK = 32          # k values per task and CAMB request; CAMB fills all 24 evolve variables (~5.4 MB per k)
TRANSFER_L_ACCURACY_BOOST = 4


def noise_tt(lmax, experiment=None):
    """Beam-deconvolved N_ell of the experiment, indexed from ell = 0: white-noise channels combined,
    or an ILC noise file (uK^2, columns ell and Deproj-0 first) with the "below" experiment under its first ell."""
    spec = EXPERIMENTS[experiment or EXPERIMENT]
    if "ilc_file" in spec:
        table = np.loadtxt(SO_NOISE_DIR / spec["ilc_file"])
        ell_file = table[:, 0].astype(int)
        if lmax > ell_file[-1]:
            raise ValueError(f"{spec['ilc_file']} stops at ell = {ell_file[-1]} < lmax = {lmax}")
        out = noise_tt(lmax, spec["below"])
        keep = ell_file <= lmax
        out[ell_file[keep]] = table[keep, 1] / T_CMB_UK**2
        return out
    arcmin = np.pi / (180.0 * 60.0)
    ell = np.arange(lmax + 1)
    inverse = np.zeros(lmax + 1)
    for noise, fwhm in spec["channels"]:
        ell_b = np.sqrt(8.0 * np.log(2.0)) / (fwhm * arcmin)
        inverse += 1.0 / ((noise / T_CMB_UK * arcmin) ** 2 * np.exp(ell**2 / ell_b**2))
    return 1.0 / inverse


def total_spectrum(lmax, experiment=None):
    """C_ell + N_ell of the experiment (default EXPERIMENT), indexed from ell = 0; zero below LMIN."""
    cl = np.zeros(lmax + 1)
    # the ell <= 2000 file for lmax <= 2000, so earlier results reproduce exactly; the longer file above
    path = CL_TT_FILE if lmax <= 2000 else CL_TT_FILE_LMAX3000
    stored = np.load(path)
    if len(stored) < lmax + 1 - LMIN:
        raise ValueError(f"{path.name} stops at ell = {len(stored) + LMIN - 1} < lmax = {lmax}")
    cl[LMIN:] = stored[: lmax + 1 - LMIN]
    out = cl + noise_tt(lmax, experiment)
    out[:LMIN] = 0.0
    return out


def chi_star():
    return float(np.load(CHI_STAR_FILE)[0])


def zeta_amplitude():
    """Real amplitude A in zeta = (i/2) i^(sum ell) A x (ell-dependent factors)."""
    return (COUPLING_G * (2 * np.pi**2 * A_S) ** 3 * (4 * np.pi) ** 4
            * K_PIVOT ** (3 * (1 - N_S)))


def fisher_prefactor():
    """|i A / 2|^2, the rotation volume 8 pi^2 of int dx dx', and the Wick factor 1/24^2."""
    return 0.25 * zeta_amplitude() ** 2 * 8 * np.pi**2 / 24**2
