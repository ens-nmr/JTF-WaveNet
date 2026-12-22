#!/usr/bin/env python3
"""Peak amplitudes (window integrals) of the 150 ms sample against the 30 ms sample, raw and for every approach. Uses the corrected FIDs of step 1.

    python 3_amplitude_correlation.py [--every N] [--no-show] [--no-save]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BLUE, LABEL, config, published_pairs, peakfit_pairs, same_points, run_for, style
from lib.common import load_cfg, new_dir
from lib.deconvolution import read_fids, to_spectrum
from lib.deconvolution import integral

TITLE_ = {"fiddle": "FIDDLE", "fiddle_hf": "FIDDLE, HF width", "phase_only": "Phase-only", "rcrd_complex": "RCRD complex", "rcrd_phase": "RCRD phase only", "fiddle_ph": "FIDDLE, phase 0/1 + baseline fitted"}
KEYS = ["fiddle", "fiddle_hf", "phase_only", "rcrd_complex", "rcrd_phase"]
COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#9d755d", "#72b7b2", "#bab0ac", "#222222"]


def amplitudes(folder: Path, fid_name: str, first: int, n_fields: int, every: int, windows, frac):
    rows = []
    for k in range(0, n_fields, every):
        p = folder / f"vd{first + k}" / fid_name
        if not p.is_file():
            continue
        _, data, axis = read_fids(p)
        for d, fid in enumerate(data):
            s = to_spectrum(fid).real
            for w, win in windows.items():
                rows.append((k, d, w, integral(s, axis.ppm, win, frac)))
    return pd.DataFrame(rows, columns=["field_index", "delay_index", "window", "A"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--every", type=int, default=1, help="use every N-th field")
    ap.add_argument("--keys", nargs="+", default=None, help="approaches to include, e.g. --keys fiddle_ph (default: the standard set)")
    ap.add_argument("--no-dl", action="store_true", help="leave out the published fits of the raw and deep-learning-predicted spectra")
    ap.add_argument("--si", action="store_true", help="SI layout: (a) no correction (window integrals), then --keys; no published/deep-learning panels, standard fonts")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    cfg = config(args)
    cmp = cfg["compare"]
    n_fields = cfg["experiments"][1] - cfg["experiments"][0] + 1
    f30, f150 = Path(cfg["fids_dir"]), Path(cfg["fids_dir_210"])
    sets = {"raw": (f30, f150)}
    base = Path(load_cfg("fitting", args.config)["fit_results_dir"])
    pfit = {}
    for k in (args.keys or KEYS):
        pf = peakfit_pairs(cfg, k, base, "A0")        # per-peak fit of the corrected spectra (8_peak_fit_r1.py)
        if pf is not None:
            pfit[k] = pf
            continue
        try:
            sets[k] = (run_for(cfg, k, f30) / "corrected_fids", run_for(cfg, k, f150) / "corrected_fids")
        except SystemExit:
            print(f"[SKIP] {k}: step 1 not run for both samples")
    rows = []
    if not args.no_dl:
        ref = next(iter(pfit.values()), None)                 # same peak/field points in every panel
        for key, n30, n150 in (() if args.si else (("raw_pub", "raw_30ms", "raw_150ms"), ("dl_pub", "predicted_30ms", "predicted_150ms"))):
            d = published_pairs(base, n30, n150, "A0_fit")
            d = (same_points(d, ref) if ref is not None else d).rename(columns={"30 ms": "A_30", "150 ms": "A_150"})
            d["variant"] = key
            d["field_index"] = d["delay_index"] = 0
            rows.append(d)
    for key, pf in pfit.items():
        d = pf.rename(columns={"30 ms": "A_30", "150 ms": "A_150"})
        d["variant"] = key
        d["field_index"] = d["delay_index"] = 0
        rows.append(d)
    for key, (a30, a150) in sets.items():
        x = amplitudes(a150, cfg["fid_name"], cfg["experiments_210"][0], n_fields, args.every, cmp["windows"], cmp["baseline_fraction"])
        y = amplitudes(a30, cfg["fid_name"], cfg["experiments"][0], n_fields, args.every, cmp["windows"], cmp["baseline_fraction"])
        d = x.merge(y, on=["field_index", "delay_index", "window"], suffixes=("_150", "_30"))
        d["variant"] = key
        rows.append(d)
        print(f"  {key} done", flush=True)
    table = pd.concat(rows)
    windows = sorted(table["window"].unique())
    col = dict(zip(windows, COLORS * 2))
    pos = table[(table.A_150 > 0) & (table.A_30 > 0)]
    lo, hi = pos[["A_150", "A_30"]].min().min() * 0.7, pos[["A_150", "A_30"]].max().max() * 1.4
    names = ([] if args.si else [k for k in ("dl_pub", "raw_pub") if k in set(table.variant)]) + [k for k in list(sets) + list(pfit) if k != "raw" or not pfit]
    ncol = 3
    nrow = (len(names) + ncol - 1) // ncol
    if not args.si:
        plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.0, 2.4 * nrow + 0.1) if args.si else (10.5, 3.6 * nrow + 0.1), layout="constrained", squeeze=False)      # own axes per panel: deep-learning amplitudes are on another scale than the FID integrals
    stats = []
    for a, key in zip(axs.flat, names):
        d = table[table.variant == key]
        p = d[(d.A_150 > 0) & (d.A_30 > 0)]
        mape = 100 * float(np.mean(np.abs(p.A_30 - p.A_150) / p.A_150))
        r = float(np.corrcoef(np.log10(p.A_150), np.log10(p.A_30))[0, 1])
        lo, hi = p[["A_150", "A_30"]].min().min() * 0.7, p[["A_150", "A_30"]].max().max() * 1.4
        xx = np.logspace(np.log10(lo), np.log10(hi), 50)
        a.plot(xx, xx, "k-", lw=0.8)
        a.plot(p.A_150, p.A_30, "o", ms=2.5 if args.si else 3.5, color=BLUE, mec="k", mew=0.15, alpha=0.7)
        a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), title=f"({'abcdef'[names.index(key)]}) " + ({"raw": "No correction", "raw_pub": "No correction", "raw_fit": "No correction"} | {k: v for k, v in TITLE_.items() if k != "fiddle_ph"} if args.si else {"raw_pub": "Raw data", "dl_pub": "DL prediction"}).get(key, "Reference deconv. (FIDDLE)"),
              xlabel="amplitude, 150 ms stab. delay (a.u.)")
        a.text(0.04, 0.96, f"MAPE {mape:.1f} %", transform=a.transAxes, va="top", fontsize=8 if args.si else 12)
        stats.append({"variant": key, "MAPE_percent": mape, "r_log": r, "n_used": len(p), "n_total": len(d), "median_ratio_30_over_150": float(np.median(p.A_30 / p.A_150))})
    for a in axs.flat:
        a.set_ylabel("amplitude, 30 ms stab. delay (a.u.)")
    for a in axs.flat[len(names):]:
        a.set_visible(False)
    st = pd.DataFrame(stats)
    print(st.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if not args.no_save:
        out = new_dir(Path(cfg["out_dir"]), "amplitudes_")
        fig.savefig(out / "amplitude_correlation.svg")
        fig.savefig(out / "amplitude_correlation.png", dpi=200)
        fig.savefig(out / "amplitude_correlation.pdf")
        table.to_csv(out / "amplitudes.csv", index=False)
        st.to_csv(out / "summary.csv", index=False)
        print(f"[SAVE] {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
