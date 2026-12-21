#!/usr/bin/env python3
"""Spectra as in analysis/experimental/2_view_predictions.py (same colours, line widths and alpha, window decay 1): shuttled input (NF), prediction,
plus reference deconvolution of the same NF input. Built as in 6_sigma_dl_vs_reference.py (first 4096 points, same ppm grid).
Top: whole spectrum; bottom: two zooms (--zoom1, --zoom2 in ppm).

    python 7_overlay_dl_fiddle.py --config .../config_nf.json [--key fiddle_ph] [--experiment 300] [--delay 0] [--no-show] [--no-save]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABEL, config, read_fids, run_for, style
from lib.common import find_array, load_cfg, load_ppm_axis, make_ft, make_ft_pt, new_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--key", default="fiddle_ph")
    ap.add_argument("--experiment", type=int, default=300)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--predictions-dir", default=None)
    ap.add_argument("--zoom1", type=float, nargs=2, default=[7.0, 8.0])
    ap.add_argument("--zoom2", type=float, nargs=2, default=[3.5, 4.4])
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11})
    cfg, icfg = config(args), load_cfg("integration", args.config)
    pts = int(icfg["points"])
    pred_dir = Path(args.predictions_dir) if args.predictions_dir else Path(icfg["example_predictions_dir"])
    ppm = np.flip(load_ppm_axis(icfg))
    exp, i = args.experiment, args.delay
    s210 = exp >= cfg["experiments_210"][0] and exp <= cfg["experiments_210"][1]
    src = Path(cfg["fids_dir_210" if s210 else "fids_dir"])
    run = run_for(cfg, args.key, src)
    cor = read_fids(run / "corrected_fids" / f"vd{exp}" / cfg["fid_name"])[1][i]
    nf = np.load(find_array(pred_dir, "nf", exp, i))
    s_nf = make_ft(nf, icfg).real
    s_rd = make_ft(np.stack([cor[:pts].real, cor[:pts].imag], 1), icfg).real
    s_dl = make_ft_pt(np.load(find_array(pred_dir, "pred", exp, i)), icfg, decay=1.0).real
    print(f"max: nf {s_nf.max():.3g}, reference deconvolution {s_rd.max():.3g}, deep learning {s_dl.max():.3g}")

    fig = plt.figure(figsize=(11, 6), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for a, (lo, hi) in zip(axs, ((0.0, 9.0), tuple(args.zoom1), tuple(args.zoom2))):
        sel = (ppm >= lo) & (ppm <= hi)
        a.plot(ppm[sel], s_nf[sel], alpha=0.55, lw=2.8, label="HRR with vibs")
        a.plot(ppm[sel], s_dl[sel], lw=1.6, label="DL prediction")
        a.plot(ppm[sel], s_rd[sel], lw=1.0, color="C2", label="Reference deconvolution")
        a.set(xlim=(hi, lo), xlabel="ppm")
        a.set_ylabel("Intensity (a.u.)")
    axs[0].legend(frameon=False, loc="upper left")
    if not args.no_save:
        out = new_dir(Path(cfg["out_dir"]), "overlay_dl_fiddle_")
        for ext in ("svg", "png", "pdf"):
            fig.savefig(out / f"overlay_dl_fiddle_vd{exp}_delay{i}.{ext}", dpi=200)
        print(f"[SAVE] {out}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
