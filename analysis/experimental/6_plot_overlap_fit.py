#!/usr/bin/env python3
"""
Fig. 5: overlapping tryptophan H-alpha (triplet) and histidine H-alpha (quartet) peaks.

  (a) HRR spectrum with vibrations and high-field reference, two relaxation delays
  (b) baseline zoom of (a)
  (c) global fit of the predicted spectrum at 11.407 T
  (d) mono-exponential decays exp(-R1*tau) from the fitted R1, at two fields
  (e) R1 dispersion

Reads data/experimental/overlap_fit/ (saved network output and fit results) and the ppm axis
from data/experimental/processing/spectrum.ft.

    python 6_plot_overlap_fit.py                    # show
    python 6_plot_overlap_fit.py --save --no-show   # write SVG and PDF to outputs/overlap_fit/<timestamp>/
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import nmrglue as ng
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "experimental" / "overlap_fit"
PPM_FILE = REPO / "data" / "experimental" / "processing" / "spectrum.ft"

POINTS = 4096
ACQ_TIME = 2.43712                  # s
SPECTROMETER_MHZ = 600.0
REGION = (3.9, 4.2)                 # ppm
ZOOM_YLIM = ((0.064, 0.682), (0.041, 0.705))   # y-limits of the two panels of (b)
EXPERIMENT = 303                    # 11.407 T
DELAYS = {0: 0.0, 6: 0.219}         # delay index -> tau (s), panels (a)-(c)
ALL_DELAYS = np.array([0.0, 0.219, 0.463, 0.741, 1.061, 1.439, 1.903, 2.5])
DECAY_FIELDS = (0.10166, 1.18957)   # T, panel (d)
PEAKS = {"triplet_4p08": ("o", "C0", "Tryptophan Hα"), "quartet_4p01": ("s", "C1", "Histidine Hα")}

STYLE = {
    "text.usetex": False, "font.family": "Arial", "font.sans-serif": ["Arial"],
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
}


def apodised_ft(signal):
    """exp(-t) window, zero-fill to twice the length, FFT."""
    t = np.linspace(0.0, ACQ_TIME, len(signal))
    return np.fft.fftshift(np.fft.fft(np.pad(signal * np.exp(-t), (0, len(signal)))))


def load_complex(kind, idx):
    arr = np.load(DATA / f"{kind}_vd{EXPERIMENT}_idx{idx}.npy")[:POINTS]
    return arr[:, 0] + 1j * arr[:, 1]


def predicted_spectrum(idx):
    """The network output is a spectrum: back to time domain, then the same processing."""
    return np.real(apodised_ft(np.fft.ifft(np.fft.ifftshift(load_complex("pred", idx)))))


def measured_spectrum(kind, idx):
    """hf / nf are FIDs."""
    fid = load_complex(kind, idx)
    t = np.linspace(0.0, ACQ_TIME, len(fid))
    padded = np.pad(fid * np.exp(-t), (0, len(fid)))
    padded[0] /= 2
    return np.real(np.fft.fftshift(np.fft.fft(padded)))


def ppm_axis():
    dic, data = ng.pipe.read(str(PPM_FILE))
    data = data[0, :POINTS] if data.ndim > 1 else data[:POINTS]
    ppm = ng.pipe.make_uc(dic, data).ppm_scale()
    return np.flip(np.linspace(ppm[0], ppm[-1], 2 * len(ppm)))


def lorentzian(x, amp, x0, width):
    return amp * (0.5 * width) ** 2 / ((x - x0) ** 2 + (0.5 * width) ** 2)


def fit_model(ppm, tau, p):
    """Components (3 triplet + 4 quartet lines) and total fit at delay tau."""
    jt, jq = p["Jt_HZ"] / SPECTROMETER_MHZ, p["Jq_HZ"] / SPECTROMETER_MHZ
    lines = [(p[a], p["C_t"] + m * jt, p["R1_t"]) for a, m in
             (("A_t_side0", -1), ("A_t_center0", 0), ("A_t_side0", 1))]
    lines += [(p[f"A_q{i}_0"], p["C_q"] + m * jq, p["R1_q"]) for i, m in
              enumerate((-1.5, -0.5, 0.5, 1.5), start=1)]
    comps = [lorentzian(ppm, a * np.exp(-r1 * tau), x0, p["gamma"]) for a, x0, r1 in lines]
    return comps, np.sum(comps, axis=0) + p["B0"]


def load_r1():
    """{peak: array of (field, R1, R1 error), sorted by field}"""
    table = {peak: [] for peak in PEAKS}
    with open(DATA / "r1_triplet_quartet.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["success"] == "1":
                table[row["peak_label"]].append([float(row[k]) for k in ("field_T", "R1_fit", "R1_fit_err")])
    return {peak: np.array(sorted(rows)) for peak, rows in table.items()}


def style_ppm_axis(ax, ylabel):
    ax.set_xlim(*REGION)
    ax.invert_xaxis()
    ax.set_xlabel("Frequency (ppm)")
    if ylabel:
        ax.set_ylabel("Intensity (a.u.)")


def corner_text(ax, text, **kw):
    ax.text(0.98, kw.pop("y", 0.98), text, transform=ax.transAxes, ha="right", va="top", fontsize=8, **kw)


def make_figure():
    ppm = ppm_axis()
    window = (ppm >= REGION[0]) & (ppm <= REGION[1])
    ppm = ppm[window]
    pars = json.loads((DATA / f"fit_params_exp{EXPERIMENT}.json").read_text())
    r1 = load_r1()

    fig, axd = plt.subplot_mosaic(
        [["raw0", "raw1"], ["zoom0", "zoom1"], ["fit0", "fit1"], ["decay0", "decay1"], ["disp", "disp"]],
        figsize=(3.35, 10.4),
        gridspec_kw={"height_ratios": [1.3, 1.0, 1.6, 1.2, 1.2], "hspace": 0.6},
    )

    for i, (idx, tau) in enumerate(DELAYS.items()):
        nf = measured_spectrum("nf", idx)[window]
        hf = measured_spectrum("hf", idx)[window]
        for row in ("raw", "zoom"):
            ax = axd[f"{row}{i}"]
            ax.plot(ppm, nf, lw=1.8, color="#9467BD")
            ax.plot(ppm, hf, lw=0.7, color="#8FD19E")
            style_ppm_axis(ax, i == 0)
        axd[f"raw{i}"].set_yticks([0, 5, 10])
        axd[f"zoom{i}"].set_ylim(*ZOOM_YLIM[i])
        axd[f"zoom{i}"].set_yticks([0.25, 0.50])
        axd[f"zoom{i}"].set_xticks([4.1, 4.0, 3.9])
        corner_text(axd[f"raw{i}"], f"τ = {tau:g} s")
        corner_text(axd[f"zoom{i}"], "baseline zoom", y=0.11)

        ax = axd[f"fit{i}"]
        y = predicted_spectrum(idx)[window]
        comps, total = fit_model(ppm, tau, pars)
        ax.plot(ppm, y, ".", ms=2.2)
        ax.plot(ppm, total, lw=1.2, color="black")
        ax.plot(ppm, y - total, lw=0.8, alpha=0.75)
        for comp in comps:
            ax.plot(ppm, comp, lw=0.7, alpha=0.55)
        style_ppm_axis(ax, i == 0)
        ax.yaxis.set_major_locator(MultipleLocator(2.5))
        corner_text(ax, f"τ = {tau:g} s")

    for i, field in enumerate(DECAY_FIELDS):
        ax = axd[f"decay{i}"]
        t_fine = np.linspace(ALL_DELAYS[0], ALL_DELAYS[-1], 400)
        for row, (peak, (marker, color, name)) in enumerate(PEAKS.items()):
            rate = r1[peak][np.isclose(r1[peak][:, 0], field), 1][0]
            ax.scatter(ALL_DELAYS, np.exp(-rate * ALL_DELAYS), marker=marker, s=10, color=color)
            ax.plot(t_fine, np.exp(-rate * t_fine), alpha=0.8, color=color)
            corner_text(ax, name, y=0.98 - 0.10 * row, color=color)
        ax.set_title(f"@ {field:.3f} T")
        ax.set_xlabel("Delay τ (s)")
    axd["decay0"].set_ylabel("Norm. intensity")
    axd["decay1"].sharey(axd["decay0"])
    axd["decay1"].tick_params(labelleft=False)

    ax = axd["disp"]
    for peak, (marker, color, name) in PEAKS.items():
        field, rate, err = r1[peak].T
        err = np.where(np.isfinite(err) & (err > 0), err, np.nan)
        ax.errorbar(field, rate, yerr=err, fmt=f"{marker}-", color=color, capsize=1, markersize=3)
    ax.set_xscale("log")
    ax.set_xlabel("Magnetic field $B_0$ (T)")
    ax.set_ylabel("R1 (s$^{-1}$)")
    handles = [Line2D([0], [0], marker=m, markersize=1, color=c, label=n) for m, c, n in PEAKS.values()]
    for text, (_, color, _) in zip(ax.legend(handles=handles, frameon=False).get_texts(), PEAKS.values()):
        text.set_color(color)

    axd["raw0"].legend(
        handles=[Line2D([0], [0], color="#9467BD", lw=1.8, label="HRR with vibrations"),
                 Line2D([0], [0], color="#8FD19E", lw=0.7, label="High Field")],
        loc="upper center", bbox_to_anchor=(1.0, 1.25), ncol=2, frameon=False)
    axd["fit0"].legend(
        handles=[Line2D([0], [0], marker=".", color="C0", ls="None", markersize=8, label="Predicted spectrum"),
                 Line2D([0], [0], color="black", lw=1.2, label="Total fit"),
                 Line2D([0], [0], color="C1", lw=0.8, alpha=0.75, label="Residual")],
        loc="upper center", bbox_to_anchor=(1.0, 1.25), ncol=3, frameon=False)

    for key, label in (("raw0", "(a)"), ("zoom0", "(b)"), ("fit0", "(c)"), ("decay0", "(d)"), ("disp", "(e)")):
        fig.text(0.01, axd[key].get_position().y1 + 0.005, label, fontsize=8)
    fig.subplots_adjust(left=0.16, right=0.97, wspace=0.25, hspace=0.6)
    return fig


def main():
    ap = argparse.ArgumentParser(description="Fig. 5: global fit of overlapping peaks and R1 dispersion")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--out", type=Path, help="folder for --save (default: outputs/overlap_fit/<timestamp>/)")
    args = ap.parse_args()
    with plt.rc_context(STYLE):
        fig = make_figure()
        if args.save:
            out = args.out or REPO / "outputs" / "overlap_fit" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            out.mkdir(parents=True, exist_ok=True)
            for ext in ("svg", "pdf"):
                fig.savefig(out / f"figure5.{ext}", bbox_inches="tight")
            print(f"Saved to {out}")
        if not args.no_show:
            plt.show()


if __name__ == "__main__":
    main()
