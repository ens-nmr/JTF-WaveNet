#!/usr/bin/env python3
"""sigma(R1): deep learning (y) against reference deconvolution (x), point by point; 150 ms and 30 ms stabilisation delay, isolated and overlapped separately.
Same estimator for both so every (field, window) has a value from each: the window integrals of the 8 delays are fitted with exp(-R1 t) (step 4 of the
approach folders), sigma = standard error of R1. Reference deconvolution = corrected FID of --key; deep learning = predicted spectra (pred_*.npy).
Both sides start from the same 4096 points (as the network input nf) and take the same path. Window-level fit, not the published per-peak fit (that cannot be matched to windows one to one). Isolated = singlet / doublet windows (assumption).

    python 6_sigma_dl_vs_reference.py [--key fiddle_ph] [--predictions-dir DIR] [--no-show] [--no-save]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import _fit_r1, config, read_fids, run_for, style
from lib.common import find_array, load_cfg, load_ppm_axis, make_ft, make_ft_pt, new_dir
from lib.deconvolution import integral

COL_ISO, COL_OVL, COL_LINE = "#c3a5e6", "#a6d9a3", "#7f7f7f"


def sigma_table(cfg, icfg, pred_dir, times, key):
    """Same path for both: first 4096 points (as the network input nf), make_ft (2x zero-fill, same ppm grid), same window integrals and fit.
    RD = the corrected FID of --key (truncated to 4096 points); DL = predicted spectrum (make_ft_pt)."""
    cmp = cfg["compare"]
    pts = int(icfg["points"])
    ppm = np.flip(load_ppm_axis(icfg))
    n_fields = cfg["experiments"][1] - cfg["experiments"][0] + 1
    first = {"30 ms": cfg["experiments"][0], "150 ms": cfg["experiments_210"][0]}
    src = {"30 ms": cfg["fids_dir"], "150 ms": cfg["fids_dir_210"]}
    run = {k: run_for(cfg, key, v) for k, v in src.items()}
    sig = lambda specs, win: _fit_r1(times, np.array([integral(s, ppm, win, cmp["baseline_fraction"]) for s in specs]))[1]
    rows = []
    for k in range(n_fields):
        for sample, f0 in first.items():
            exp = f0 + k
            pc = run[sample] / "corrected_fids" / f"vd{exp}" / cfg["fid_name"]
            if not pc.is_file():
                continue
            cor = read_fids(pc)[1]
            rd_specs = [make_ft(np.stack([c[:pts].real, c[:pts].imag], 1), icfg).real for c in cor]
            dl_specs = []
            for i in range(len(times)):
                p = find_array(pred_dir, "pred", exp, i)
                if p is None:
                    break
                dl_specs.append(make_ft_pt(np.load(p), icfg).real)
            if len(dl_specs) < len(times):
                continue
            for name, win in cmp["windows"].items():
                rows.append({"field_index": k, "sample": sample, "window": name, "rd": sig(rd_specs, win), "dl": sig(dl_specs, win)})
        print(f"  field {k + 1}/{n_fields}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--key", default="fiddle_ph", help="reference-deconvolution approach")
    ap.add_argument("--predictions-dir", default=None)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10})
    cfg = config(args)
    icfg = load_cfg("integration", args.config)
    times = np.array(icfg["decay_times_s"])
    pred_dir = Path(args.predictions_dir) if args.predictions_dir else Path(icfg["example_predictions_dir"])
    d = sigma_table(cfg, icfg, pred_dir, times, args.key)
    d = d[np.isfinite(d.rd) & np.isfinite(d.dl) & (d.rd > 0) & (d.dl > 0)]
    d["isolated"] = d.window.str.startswith(("singlet", "doublet"))

    fig, axs = plt.subplots(2, 2, figsize=(8.0, 7.2), layout="constrained", squeeze=False)
    lines = ["sigma(R1), window-level fit, same estimator for both. y = deep learning, x = reference deconvolution (" + args.key + "). 'below' = share with DL < RD.", ""]
    for r, sample in enumerate(("150 ms", "30 ms")):
        for c, iso in enumerate((True, False)):
            a = axs[r, c]
            q = d[(d["sample"] == sample) & (d.isolated == iso)]
            kind = "isolated" if iso else "overlapped"
            a.scatter(q.rd, q.dl, s=14, marker="o" if iso else "^", color=COL_ISO if iso else COL_OVL, edgecolor="k", linewidth=0.2, alpha=0.85)
            both = np.r_[q.rd, q.dl]
            lo, hi = both.min() / 1.4, both.max() * 1.4
            a.plot([lo, hi], [lo, hi], color=COL_LINE, lw=1.0, ls="--")
            a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel=rf"$\sigma(R_1)$ RD, {sample} stab. delay", ylabel=rf"$\sigma(R_1)$ DL, {sample} stab. delay",
                  title=f"{sample} stab. delay, {kind}")
            a.grid(True, which="both", ls=":", alpha=0.35)
            lines.append(f"{sample}, {kind}: n={len(q)}; DL below RD in {100 * np.mean(q.dl < q.rd):.0f} %; median DL/RD {np.median(q.dl / q.rd):.2f}")
    print("\n".join(lines))
    if not args.no_save:
        out = new_dir(Path(cfg["out_dir"]), "sigma_dl_vs_reference_")
        for ext in ("svg", "png", "pdf"):
            fig.savefig(out / f"sigma_dl_vs_reference.{ext}", dpi=200)
        d.to_csv(out / "sigma_table.csv", index=False)
        (out / "summary.txt").write_text("\n".join(lines) + "\n")
        print(f"[SAVE] {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
