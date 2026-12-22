#!/usr/bin/env python3
"""FIDDLE kernel C(t) in the frequency domain, as two figures: (1) magnitude |C(f)|, (2) phase of C(f).

    python 8_plot_kernel_freq.py [--experiment 300] [--delay 0] [--xlim 12 -2] [--no-show] [--no-save]
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import _finish, config, correct, mdir, method_key, parser, resolve_lambda, style
from lib.common import new_dir
from lib.deconvolution import read_fids, to_spectrum

BLUE = "#4c72b0"

if __name__ == "__main__":
    ap = parser(__doc__, "fiddle_ph_raw")
    ap.add_argument("--experiment", type=int, default=300)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--xlim", type=float, nargs=2, default=None, help="ppm range, high to low (default: whole axis)")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    key, cfg = method_key("fiddle_ph_raw", args), config(args)
    _, data, axis = read_fids(Path(cfg["fids_dir"]) / f"vd{args.experiment}" / cfg["fid_name"])
    res, _ = correct(key, data[args.delay], axis, cfg, resolve_lambda(cfg, key))
    ck, ppm = to_spectrum(res["correction"]), axis.ppm
    xlim = tuple(args.xlim) if args.xlim else (ppm.max(), ppm.min())
    out = None if args.no_save else new_dir(mdir(cfg, key), "kernel_freq_")

    for name, y, ylabel in (("magnitude", np.real(ck), "|C(f)|"), ("phase", np.angle(ck), "phase of C(f) (rad)")):
        fig, a = plt.subplots(figsize=(8, 3.2), layout="constrained")
        a.plot(ppm, y, color=BLUE, lw=0.9)
        a.set(xlim=xlim, xlabel="chemical shift (ppm)", ylabel=ylabel)
        _finish(fig, plt, args, out, f"kernel_{name}_vd{args.experiment}_delay{args.delay}.svg")
