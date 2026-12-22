"""Per-peak global R1 fit of the 8 relaxation delays of one spectral window, rebuilt from the model description shipped with the published fits
(data/experimental/fitting/config.json: windows, multiplet peaks, fit defaults). This is NOT the original fitting code (it is not part of the repository);
it is checked against the published tables (see 8_check_peak_fit.py) before it is used on other spectra.

Model for window w, delay tau (real part of a phased spectrum, ppm axis):
    S(x, tau) = sum_p A_p exp(-R1_p tau) * sum_l w_l L(x; c_p + s_l, gamma) + b0 + b1 (x - x_mid)
  L = Lorentzian of half width gamma (ppm), lines of a multiplet 1 + n couplings of J Hz, weights binomial (or free for 'free_line_amps' peaks).
Free: gamma (shared), b0, b1 (shared), per peak A, R1, centre, J (and line weights).
"""
import numpy as np
from math import comb
from scipy.optimize import least_squares

MHZ = 600.0


def _lines(center, J, n, w):
    k = np.arange(n + 1)
    pos = center + (k - n / 2.0) * J / MHZ
    return pos, w


def _binom(n):
    c = np.array([comb(n, k) for k in range(n + 1)], float)
    return c / c.sum()


def fit_window(spectra, ppm, taus, win, defaults, baseline="shared", free_centres=True):
    """spectra: list of real spectra (one per delay), ppm ascending. win: one entry of config['windows']. Returns {peak_label: (A0, A0_err, R1, R1_err)}."""
    sel = (ppm >= win["ppm_min"]) & (ppm <= win["ppm_max"])
    x = ppm[sel]
    Y = np.array([s[sel] for s in spectra])
    taus = np.asarray(taus, float)
    peaks = win["peaks"]
    npk, nt = len(peaks), len(taus)
    d = defaults
    scale = float(np.abs(Y).max()) or 1.0
    xm = x.mean()
    # parameter vector: [gamma, b0, b1, per peak: A, R1, c, J, (free line weights...)]
    p0, lo, hi, layout = [d["gamma0_ppm"]], [d["gamma_min_ppm"]], [d["gamma_max_ppm"]], []
    p0 += [0.0, 0.0]; lo += [-np.inf, -np.inf]; hi += [np.inf, np.inf]
    for pk in peaks:
        n = pk["n"]
        free = pk.get("free_line_amps", False)
        A0 = float(Y[0][np.abs(x - pk["center0"]) < 0.03].max() if (np.abs(x - pk["center0"]) < 0.03).any() else scale) * np.pi * d["gamma0_ppm"] * (n + 1) * 0.5
        start = len(p0)
        p0 += [max(A0, 1e-6), d["R1_0"] / 5.0, pk["center0"], pk.get("J_hz0", 7.0) if n else 0.0]
        lo += [0.0, d["R1_min"], pk["center0"] - 0.03, d["J_min_Hz"] if n else -1e-9]
        hi += [np.inf, d["R1_max"], pk["center0"] + 0.03, d["J_max_Hz"] if n else 1e-9]
        if free:
            wl = np.array(pk["line_amp0"], float)
            p0 += list(wl / wl.sum()); lo += [0.0] * len(wl); hi += [1.0] * len(wl)
        layout.append((start, n, free))

    def model(p):
        g, b0, b1 = p[0], p[1], p[2]
        out = np.zeros((nt, len(x))) + (b0 + b1 * (x - xm)) * scale
        for (s, n, free) in layout:
            A, R1, c, J = p[s:s + 4]
            w = p[s + 4:s + 5 + n] if free else _binom(n)
            if free:
                w = w / max(w.sum(), 1e-12)
            pos, ww = _lines(c, J, n, w)
            shape = sum(wi * g / ((x - pi) ** 2 + g ** 2) for wi, pi in zip(ww, pos)) / np.pi
            out += (A * np.exp(-R1 * taus))[:, None] * shape[None, :]
        return out

    def resid(p):
        return ((model(p) - Y) / scale).ravel()

    try:
        r = least_squares(resid, np.array(p0, float), bounds=(lo, hi), x_scale="jac", max_nfev=400)
        J = r.jac
        dof = max(resid(r.x).size - len(r.x), 1)
        cov = np.linalg.pinv(J.T @ J) * float(np.sum(r.fun ** 2) / dof)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except Exception:
        return {pk["label"]: (np.nan, np.nan, np.nan, np.nan) for pk in peaks}
    return {pk["label"]: (r.x[s], err[s], r.x[s + 1], err[s + 1]) for pk, (s, n, f) in zip(peaks, layout)}


# Two windows of the published tables that are not in the shipped config.json (window range, peak labels and number of couplings n from the published table;
# the starting positions and J are read off the spectrum, the labels are only names).
EXTRA_WINDOWS = [
    {"label": "aromatic_7p62_7p88", "group": "aromatic", "ppm_min": 7.62, "ppm_max": 7.88,
     "peaks": [{"label": "singlet_7p78", "center0": 7.83, "n": 0},
               {"label": "doublet_7p72", "center0": 7.77, "n": 1, "J_hz0": 12.0}]},
    {"label": "quartet_3p77_region_3p67_3p84", "group": "aliphatic", "ppm_min": 3.67, "ppm_max": 3.93,
     "peaks": [{"label": "quartet_3p77", "center0": 3.81, "n": 3, "J_hz0": 7.0}]},
]
