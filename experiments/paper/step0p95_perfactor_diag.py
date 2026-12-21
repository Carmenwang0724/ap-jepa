"""Per-factor diagnostic for the real-encoder n=3 'failure' in Step 0.95.

Question: is the apjepa loss at n3_position a STRUCTURAL failure, or the mean over
a near-degenerate pair (rho 0.267 vs 0.234, gap 0.033) that our own rate law says
cannot be axis-resolved?  Prediction (preregistered here, before running):
  - factor 0 (rho=0.514, well separated): apjepa per-factor curve shows the small-K
    window and a >=0.9 ceiling, like n2_A1;
  - factors 1,2 (near-degenerate): apjepa caps low (within-pair rotation), iso_linear
    unaffected -> they alone explain the mean-level loss.
If instead factor 0 ALSO shows no window / low ceiling, the failure is structural and
the 5.1 decision headline must be rescoped.  Diagnostic only - 5 seeds, not a gate.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from step0p95_motivation import (  # noqa: E402
    SETTINGS, embed, head_readout, pick_readout, pretrain_encoder,
)

OUT = str(REPO_ROOT / "results/paper/step0p95/perfactor_diag.json")
KS = [3, 8, 12, 50]
SEEDS = range(5)

rho_vec = SETTINGS["n3_position"]
n = len(rho_vec)
res = {}
for seed in SEEDS:
    enc_d, mix_d = pretrain_encoder(rho_vec, "diagonal", seed)
    enc_i, mix_i = pretrain_encoder(rho_vec, "identity", seed)
    rng = np.random.default_rng(1000 + seed)
    z_pool = rng.standard_normal((4000, n))
    z_test = rng.standard_normal((20000, n))
    hd_pool, hd_test = embed(enc_d, mix_d, z_pool), embed(enc_d, mix_d, z_test)
    hi_pool, hi_test = embed(enc_i, mix_i, z_pool), embed(enc_i, mix_i, z_test)
    # coordinate-factor |corr| matrix of the diagonal encoder (axis quality evidence)
    C = np.abs(np.corrcoef(hd_test.T, z_test.T)[:n, n:])
    cell = {"corr_matrix": C.round(3).tolist(), "readout": {}}
    for K in KS:
        idx = rng.choice(4000, size=K, replace=False)
        zc, hdc, hic = z_pool[idx], hd_pool[idx], hi_pool[idx]
        cell["readout"][K] = {
            "apjepa": [float(pick_readout(hdc, zc, hd_test, z_test, k)) for k in range(n)],
            "iso_linear": [float(head_readout(hic, zc, hi_test, z_test, k, "linear"))
                           for k in range(n)],
        }
    res[str(seed)] = cell
    print(f"seed {seed} done", flush=True)

with open(OUT, "w") as f:
    json.dump(res, f, indent=1)
print("wrote", OUT)
