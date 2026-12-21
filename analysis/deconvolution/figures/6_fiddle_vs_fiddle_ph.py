#!/usr/bin/env python3
"""One figure, FIDDLE vs FIDDLE with phase 0/1 and baseline fitted (fiddle_ph), same FID (default experiment 300, delay 0).
Per approach, two rows: [reference peak + ideal fit | real part of kernel in frequency (C(f) - 1, +-100 Hz)] and, full width, [whole spectrum before/after]. Same colours as 2_reference_and_kernel_figure.py.

    python 6_fiddle_vs_fiddle_ph.py [--experiment 300] [--delay 0] [--no-show] [--no-save]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, correct, mdir
from lib.common import new_dir
from lib.deconvolution import measure_peak, peak_window, read_fids, to_spectrum

KEYS = {"fiddle": "FIDDLE", "fiddle_ph": "FIDDLE, phase 0/1 and baseline fitted", "fiddle_ph_raw": "FIDDLE, phase 0/1 and baseline fitted, no floor / gain cap / taper"}
GREEN, PURPLE, GREY = (0.4, 0.75, 0.4), (0.6, 0.4, 0.85), "0.6"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--experiment", type=int, default=300)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--keys", nargs="+", default=["fiddle", "fiddle_ph"], choices=list(KEYS), help="approaches, one block each")
    ap.add_argument("--khz", type=float, default=100.0, help="half range of the kernel panels (Hz)")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import style

    style(plt)
    cfg = config(args)
    _, data, axis = read_fids(Path(cfg["fids_dir"]) / f"vd{args.experiment}" / cfg["fid_name"])
    fid, ppm, hz = data[args.delay], axis.ppm, axis.hz
    before = to_spectrum(fid)
    top = before.real.max()
    p0 = ppm[int(np.argmax(before.real))]
    fig = plt.figure(figsize=(11, 3.1 * len(args.keys)), layout="constrained")
    sub = np.atleast_1d(fig.subfigures(len(args.keys), 1))
    lines = []
    for sf, (k, title) in zip(sub, ((k, KEYS[k]) for k in args.keys)):
        res, ref = correct(k, fid, axis, cfg)
        after = to_spectrum(res["corrected"])
        d = to_spectrum(res["correction"] - 1)           # the distortion without the constant 1 (spike at the carrier)
        gs = sf.add_gridspec(2, 2, height_ratios=[1, 0.9])
        # reference peak
        a = sf.add_subplot(gs[0, 0])
        lo, hi = ppm[ref.mask].min(), ppm[ref.mask].max()
        v = (ppm > lo - 0.04) & (ppm < hi + 0.04)
        s = before.real[v].max()
        a.plot(ppm[v], before.real[v] / s, color=GREEN, lw=3, label="measured")
        a.plot(ppm[ref.mask], to_spectrum(ref.ideal).real[ref.mask] / s, color=PURPLE, lw=1.5, label="ideal fit")
        a.set(xlim=(hi + 0.04, lo - 0.04), yticks=[], xlabel="$^1$H (ppm)", title="reference peak 7.06 ppm")
        a.legend(frameon=False, fontsize=7, loc="upper left")
        # kernel Re / Im in frequency (minus the constant)
        w = np.abs(hz) <= args.khz
        a = sf.add_subplot(gs[0, 1])
        a.plot(hz[w], d.real[w], color=PURPLE, lw=0.9)
        a.set(xlabel="frequency from carrier (Hz)", title="Re[C(f) \u2212 1]")
        # whole spectrum, wide
        a = sf.add_subplot(gs[1, :])
        a.plot(ppm, before.real / top, color=GREEN, lw=1.2, label="before")
        a.plot(ppm, after.real / top, color=PURPLE, lw=1.0, label="after")
        a.set(xlim=(9.0, 0.5), ylim=(-0.05, 1.12), yticks=[], xlabel="$^1$H (ppm)", title="whole spectrum")
        a.legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
    print("\n".join(lines))
    if not args.no_save:
        out = new_dir(Path(cfg["out_dir"]), "fiddle_blocks_" + "_".join(args.keys) + "_")
        tag = f"vd{args.experiment}_delay{args.delay}"
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out / f"fiddle_vs_fiddle_ph_{tag}.{ext}", dpi=200)
        (out / "summary.txt").write_text("\n".join(lines) + "\n")
        print(f"[SAVE] {out}")
    if not args.no_show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
