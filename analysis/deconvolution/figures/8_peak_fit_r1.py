#!/usr/bin/env python3
"""Per-peak R1 of the reference-deconvolved spectra, fitted with the peak model of the published fits (peak_fit.py), for both samples (30 ms, 150 ms).
Only the corrected spectra are fitted here; raw and deep-learning R1 come from the published tables. Writes <out_dir>/<key>/peakfit_r1.csv
(columns field_index, window, peak, R1_30, R1_150, ...), which 4_r1_correlation.py then uses for the reference-deconvolution panel.

    python 8_peak_fit_r1.py --config .../config_nf_ph.json [--key fiddle]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, mdir, read_fids, run_for
from lib.common import load_cfg, load_ppm_axis, make_ft
from peak_fit import EXTRA_WINDOWS, fit_window


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--key", default="fiddle")
    args = ap.parse_args()
    cfg, icfg = config(args), load_cfg("integration", args.config)
    fcfg = json.loads((Path(load_cfg("fitting", args.config)["fit_results_dir"]) / "config_raw.json").read_text())
    ppm = np.flip(load_ppm_axis(icfg))
    pts = int(icfg["points"])
    taus = fcfg["delays"]["vdlist_s"]
    n_fields = cfg["experiments"][1] - cfg["experiments"][0] + 1
    first = {"30": cfg["experiments"][0], "150": cfg["experiments_210"][0]}
    src = {"30": cfg["fids_dir"], "150": cfg["fids_dir_210"]}
    raw = args.key == "raw_fit"                           # raw_fit = the uncorrected input, fitted the same way (reference for the comparison)
    run = {} if raw else {s: run_for(cfg, args.key, d) for s, d in src.items()}
    rows = []
    for k in range(n_fields):
        for s in ("30", "150"):
            exp = first[s] + k
            cor = read_fids((Path(src[s]) if raw else run[s] / "corrected_fids") / f"vd{exp}" / cfg["fid_name"])[1]
            specs = [make_ft(np.stack([c[:pts].real, c[:pts].imag], 1), icfg).real for c in cor]
            for w in fcfg["windows"] + EXTRA_WINDOWS:
                for peak, (a, ea, r1, er1) in fit_window(specs, ppm, taus, w, fcfg["fit_defaults"]).items():
                    rows.append({"field_index": k, "sample": s, "window": w["label"], "peak": peak, "A0": a, "A0_err": ea, "R1": r1, "R1_err": er1})
        print(f"  field {k + 1}/{n_fields}", flush=True)
    t = pd.DataFrame(rows)
    w = t.pivot_table(index=["field_index", "window", "peak"], columns="sample", values=["R1", "R1_err", "A0"]).dropna()
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    out = mdir(cfg, args.key) / "peakfit_r1.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    w.reset_index().to_csv(out, index=False)
    ok = w[(w.R1_30 > 0) & (w.R1_150 > 0)]
    print(f"{len(ok)} peak/field pairs; MAPE {100 * np.mean(np.abs(ok.R1_30 - ok.R1_150) / ok.R1_150):.1f} %; [SAVE] {out}")


if __name__ == "__main__":
    main()
