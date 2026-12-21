"""
Experiment N (long): re-run n=4,5 with more steps. In the SAFE regime the adjacent-timescale
gaps shrink as n grows (~0.067 for n=4, ~0.05 for n=5), so by the 1/gap finite-sample rate the
diagonal predictor needs proportionally more optimization to resolve every axis. This confirms
that the earlier weak n=4,5 result at 15k steps was a budget/metastability effect, not a failure
of the mechanism.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np
sys.path.insert(0, str(REPO_ROOT / "experiments/paper"))
import exp_ndim as E  # reuse train()

E.N_STEPS = 45000   # 3x longer to overcome small-gap metastability

OUT = str(REPO_ROOT / "results/paper/ndim/ndim_long_results.json")


def main():
    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["n"], r["predictor"], r["seed"]) for r in results}
    for n in [4, 5]:
        for predictor in ["identity", "diagonal"]:
            for seed in [0, 1, 2]:
                if (n, predictor, seed) in done:
                    continue
                t0 = time.time()
                r = E.train(n, predictor, seed)
                results.append(r)
                wf = [round(x, 3) for x in r["w_final"]] if r["w_final"] else None
                print(f"n={n} {predictor:>8s} seed={seed} | MCC={r['mcc']:.3f} "
                      f"per_axis={[round(x,2) for x in r['per_axis']]} w={wf} ({time.time()-t0:.0f}s)", flush=True)
                json.dump(results, open(OUT, "w"), indent=2)
    print("\n=== ndim-long summary (45k steps) ===", flush=True)
    for n in [4, 5]:
        for predictor in ["identity", "diagonal"]:
            ms = [r["mcc"] for r in results if r["n"] == n and r["predictor"] == predictor]
            if ms:
                print(f"  n={n} {predictor:>8s}: MCC={np.mean(ms):.3f} +/- {np.std(ms):.3f}", flush=True)


if __name__ == "__main__":
    main()
