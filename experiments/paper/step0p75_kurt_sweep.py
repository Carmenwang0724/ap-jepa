"""
Step 0.75b: insurance-premium sweep at n=5 (theory-guided iteration).

Hypothesis: the kurtosis surrogate's frame perturbation ("insurance premium") compounds
with n, capping full-state n=5 recovery at MCC ~0.65-0.71 regardless of training budget
(12k vs 30k identical). The harmonic-exclusion margin is enormous (excess kurtosis 12 ->
penalty 144*lam vs slowness gain ~0.2-0.4), so lam_kurt can drop 10x and still lock out
harmonics while perturbing the frame far less.

Sweep: n5 whitening (exclusion control, 3 seeds) ; n5 gaussianity lam_kurt in {3, 1}
(5 seeds each). Success = velocities still ENTER (best|corr| > 0.45 both) AND MCC rises
toward the subspace-feasible ceiling (~0.85; sin/cos pair unresolvable at gap 0.014).
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np
import torch

sys.path.insert(0, str(REPO_ROOT / "experiments/synthetic_ou"))
from data import MixingFunction                      # noqa: E402
from losses import whitening_loss, gaussianity_loss  # noqa: E402
from scipy.optimize import linear_sum_assignment     # noqa: E402

OUT = str(REPO_ROOT / "results/paper/step0p75/kurt_sweep.json")
LAM = {"wrist": 0.011886, "shoulder_sin": 0.023605, "shoulder_cos": 0.025939,
       "shoulder_vel": 0.068935, "wrist_vel": 0.100093}
FN = ["wrist", "shoulder_sin", "shoulder_cos", "shoulder_vel", "wrist_vel"]
RHO7 = [float(np.exp(-7 * LAM[k])) for k in FN]


def train(reg, lam_kurt, seed, steps=12000):
    n = 5
    rho = torch.tensor(RHO7, dtype=torch.float32)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = MixingFunction(n, 5 * n, seed=0)
    torch.manual_seed(seed); np.random.seed(seed)
    import torch.nn as nn
    enc = nn.Sequential(nn.Linear(5 * n, 64), nn.LeakyReLU(0.2),
                        nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, n))
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    for step in range(steps):
        z = torch.randn(512, n)
        zp = rho * z + noise * torch.randn(512, n)
        with torch.no_grad():
            x, xp = mixing(z), mixing(zp)
        y, yp = enc(x), enc(xp)
        w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
        pred = w * y
        if reg == "whitening":
            loss = whitening_loss(pred, yp, y)
        else:
            loss = gaussianity_loss(pred, yp, y, lam_kurt=lam_kurt)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(20000, n)
        h = enc(mixing(z_ev)).numpy(); zn = z_ev.numpy()
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C[i, j] = abs(np.corrcoef(h[:, i], zn[:, j])[0, 1])
    ri, ci = linear_sum_assignment(-C)
    return {"per_factor_best_corr": [round(v, 3) for v in C.max(0).tolist()],
            "matched_mcc": round(float(C[ri, ci].mean()), 3)}


def main():
    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["reg"], r.get("lam_kurt"), r["seed"]) for r in results}
    grid = ([("whitening", None, s) for s in range(3)]
            + [("gaussianity", 3.0, s) for s in range(5)]
            + [("gaussianity", 1.0, s) for s in range(5)])
    for reg, lk, seed in grid:
        if (reg, lk, seed) in done:
            continue
        t0 = time.time()
        r = train(reg, lk, seed)
        row = {"reg": reg, "lam_kurt": lk, "seed": seed, **r}
        results.append(row)
        pf = dict(zip(FN, r["per_factor_best_corr"]))
        print(f"[{reg} lam_kurt={lk}] seed={seed}: {pf} mcc={r['matched_mcc']} "
              f"({time.time()-t0:.0f}s)", flush=True)
        json.dump(results, open(OUT, "w"), indent=2)

    print("\n=========== SWEEP SUMMARY ===========", flush=True)
    import collections
    agg = collections.defaultdict(list)
    for r in results:
        agg[(r["reg"], r.get("lam_kurt"))].append(r)
    for k, rs in sorted(agg.items(), key=lambda t: str(t[0])):
        mccs = [r["matched_mcc"] for r in rs]
        vel_in = [min(r["per_factor_best_corr"][3], r["per_factor_best_corr"][4]) > 0.45
                  for r in rs]
        print(f"  {k}: MCC={np.mean(mccs):.3f}+-{np.std(mccs):.3f}  "
              f"velocities-in {sum(vel_in)}/{len(rs)}", flush=True)


if __name__ == "__main__":
    main()
