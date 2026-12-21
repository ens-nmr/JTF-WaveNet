#!/usr/bin/env python3
"""Write the network input (nf_*.npy, 4096 points, the raw FID cut to its first 4096 points and scaled) as NMRPipe FIDs in the layout of
organized_fids_*, so that every reference-deconvolution script can run on exactly the spectra the deep-learning method gets.
Header (sw, obs, carrier) is copied from the raw FID file; the scale of nf is kept. Output: <out>/organized_nf_300-329 and organized_nf_210_239
and config_nf.json (the same config with these input folders and out_dir = outputs/deconvolution_nf).

    python make_nf_fids.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.common import CONFIG, find_array, load_cfg
from lib.deconvolution import read_fids, write_fids

cfg, icfg = load_cfg("deconvolution"), load_cfg("integration")
pred = Path(icfg["example_predictions_dir"])
root = Path(CONFIG).resolve().parents[1] / "outputs" / "nf_inputs"
n_delays = len(icfg["decay_times_s"])
for tag, src, (a, b) in (("300-329", cfg["fids_dir"], cfg["experiments"]), ("210_239", cfg["fids_dir_210"], cfg["experiments_210"])):
    dst = root / f"organized_nf_{tag}"
    for exp in range(a, b + 1):
        dic, data, _ = read_fids(Path(src) / f"vd{exp}" / cfg["fid_name"])
        nf = []
        for i in range(n_delays):
            x = np.load(find_array(pred, "nf", exp, i))
            nf.append(x[:, 0] + 1j * x[:, 1])
        nf = np.array(nf)
        dic = dict(dic)
        dic["FDSIZE"] = float(nf.shape[1])
        dic["FDF2TDSIZE"] = float(nf.shape[1])
        out = dst / f"vd{exp}" / cfg["fid_name"]
        if not out.exists():
            write_fids(out, dic, nf)
    print("written", dst)
all_cfg = json.loads(Path(CONFIG).read_text())
d = all_cfg["deconvolution"]
d["fids_dir"], d["fids_dir_210"] = str(root / "organized_nf_300-329"), str(root / "organized_nf_210_239")
d["out_dir"] = str(root.parent / "deconvolution_nf")
(root / "config_nf.json").write_text(json.dumps(all_cfg, indent=2))
print("config:", root / "config_nf.json")
