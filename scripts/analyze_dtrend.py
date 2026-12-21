"""Pre-registered analysis for Round 4 (d-trend). Committed BEFORE the runs.

Reads results/pixel/cellIIIP/fullpose_d{D}_lamb{L}.json (from eval_fullpose
--pattern/--out) plus each run's result.json (for w_final), and scores the
four registered predictions P1-P4 exactly as defined here. No other metric
may be quoted for the trend without an explicit post-hoc disclosure.

    python scripts/analyze_dtrend.py            # run locally after pulling the results
"""
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CANDS = [os.path.join(REPO, "results", "pixel", "cellIIIP"),
          os.path.join(os.path.dirname(REPO), "results_gpu", "results", "pixel", "cellIIIP")]
BASE = next((c for c in _CANDS if os.path.exists(os.path.join(c, "fullpose_d16_lamb0.1.json"))), _CANDS[0])
DS, LS = [8, 16, 32], ["0.1", "0.5"]
VIS = [str(k) for k in range(1, 9)]
LEGS = ["3", "4", "8"]                      # bthigh, bshin, ffoot
ROOTZ, FFOOT = "1", "8"


def live_slots(lamb, d):
    ns = []
    for f in glob.glob(os.path.join(
            BASE, f"cellIIIP_diagonal_sigreg_lamb={lamb}_seed=*_d={d}", "result.json")):
        w = json.load(open(f)).get("w_final")
        if w:
            ns.append(int((np.abs(np.array(w)) > 0.1).sum()))
    return ns


def main():
    print(f"{'d':>4} {'lamb':>5} | {'tot probe d/i':>14} | {'legs gap i-d':>12} "
          f"| {'live':>5} | {'rootz w/p':>10} | {'ffoot sgl':>9} | {'gate d/i':>8}")
    for d in DS:
        for L in LS:
            fp = os.path.join(BASE, f"fullpose_d{d}_lamb{L}.json")
            if not os.path.exists(fp):
                print(f"{d:>4} {L:>5} | (missing {os.path.basename(fp)})")
                continue
            runs = json.load(open(fp))["runs"]
            D_ = [r for r in runs if r["pred"] == "diagonal"]
            I_ = [r for r in runs if r["pred"] == "identity"]
            tot = lambda G: np.mean([sum(max(r["probe"][k], 0) for k in VIS) for G_ in [G] for r in G_])
            legs = lambda G: np.mean([np.mean([r["probe"][k] for k in LEGS]) for r in G])
            gap = legs(I_) - legs(D_)                              # P1
            live = live_slots(L, d)                                # P2
            ds = sorted(D_, key=lambda r: r["seed"]); is_ = sorted(I_, key=lambda r: r["seed"])
            rz_d = np.array([r["single"][ROOTZ] for r in ds])
            rz_i = np.array([r["single"][ROOTZ] for r in is_])
            n = min(len(rz_d), len(rz_i))
            wins = int((rz_d[:n] > rz_i[:n]).sum())
            p = wilcoxon(rz_d[:n], rz_i[:n]).pvalue if n >= 5 else float("nan")  # P3
            ff = np.mean([r["single"][FFOOT] for r in ds])
            g_d = sum(r["p"] < 0.05 for r in D_); g_i = sum(r["p"] < 0.05 for r in I_)  # P4
            print(f"{d:>4} {L:>5} | {tot(D_):6.2f}/{tot(I_):6.2f} | {gap:>+12.3f} "
                  f"| {np.mean(live) if live else float('nan'):>5.1f} "
                  f"| {wins}/{n} {p:6.3f} | {ff:>9.3f} | {g_d}/{len(D_)} {g_i}/{len(I_)}")
    print("\nRegistered readings: P1 gap shrinks with d at lamb=0.1; P2 live"
          " slots flat in d at 0.5, saturating not tracking d at 0.1;"
          " P3 rootz wins at every d, ffoot single stays low; P4 gate"
          " rejections do not inflate with d. n=5/arm: Wilcoxon floor 0.0625,"
          " so per-d P3 is directional; the trend across d carries the weight.")


if __name__ == "__main__":
    main()
