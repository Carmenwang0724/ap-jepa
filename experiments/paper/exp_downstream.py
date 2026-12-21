"""
Experiment W (why care / downstream): the practical consequence of rotation- vs
permutation-identifiability.

Klindt et al. (Thm 5.4) show optimal planning in the learned latent equals planning in true
world coordinates ONLY for rotation-INVARIANT costs. Most real task/safety costs are NOT
rotation-invariant: "keep joint angle z1 below a threshold", "drive factor z1 to a setpoint",
"monitor factor z1". These require reading off a SINGLE factor from a SINGLE coordinate.

We show the sharp practical gap:
  - full_probe_r2  (predict z_k from ALL embedding coords): rotation-INVARIANT ->
                   ~equal and high for identity and diagonal. This is the metric that hides
                   the problem.
  - single_coord_r2 (best SINGLE embedding coord predicting z_k, affine): rotation-SENSITIVE.
                   High for the diagonal (permutation) rep -- each factor has a dedicated,
                   readable coordinate. LOW for the identity (rotation) rep -- every factor is
                   smeared across all coordinates, so no single coordinate is readable.
  - task: threshold-monitor accuracy using the single best coordinate (a safety-monitor proxy).

Same anisotropic-OU setup and whitening reg as the main identity-vs-diagonal experiment.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np
import torch

SYN = str(REPO_ROOT / "experiments/synthetic_ou")
sys.path.insert(0, SYN)
from data import MixingFunction        # noqa: E402
from models import Encoder             # noqa: E402
from losses import whitening_loss      # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from scipy.optimize import linear_sum_assignment   # noqa: E402

OUT_DIR = str(REPO_ROOT / "results/paper/downstream")
os.makedirs(OUT_DIR, exist_ok=True)

# Safe regime (rho1^2 <= rho2) so whitening-diagonal cleanly recovers axes and the
# identity-vs-diagonal (rotation-vs-permutation) contrast is not confounded by the He2 spoiler.
RHO = [0.70, 0.50]
D_LATENT, D_OBS = 2, 10
HIDDEN, BATCH, N_STEPS, LR, N_EVAL = 64, 512, 12000, 1e-3, 20000
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]


def single_coord_r2(h, z):
    """For each true factor z_k, best single-coordinate affine R^2 (max over embedding coords)."""
    n_h, n_z = h.shape[1], z.shape[1]
    best = []
    for k in range(n_z):
        r2s = []
        for j in range(n_h):
            hj = h[:, j:j + 1]
            r2s.append(LinearRegression().fit(hj, z[:, k]).score(hj, z[:, k]))
        best.append(max(r2s))
    return best


def full_probe_r2(h, z):
    return [LinearRegression().fit(h, z[:, k]).score(h, z[:, k]) for k in range(z.shape[1])]


def monitor_accuracy(h, z):
    """Safety-monitor proxy: predict sign(z_k - median) from the single best embedding coord.
    Uses a 1-D logistic-free threshold rule (best affine + sign), reports balanced accuracy."""
    accs = []
    for k in range(z.shape[1]):
        target = (z[:, k] > np.median(z[:, k])).astype(int)
        best_acc = 0.5
        for j in range(h.shape[1]):
            hj = h[:, j]
            # best threshold via sorting; try both polarities
            order = np.argsort(hj)
            t_sorted = target[order]
            # cumulative accuracy of "predict 1 above threshold"
            cum = np.cumsum(t_sorted)
            total1 = cum[-1]; ntot = len(target)
            # for split at position i: below=0..i predicted 0, above predicted 1
            idx = np.arange(1, ntot)
            below1 = cum[:-1]
            above1 = total1 - below1
            correct = (idx - below1) + above1        # predicted0-correct + predicted1-correct
            acc = correct / ntot
            best_acc = max(best_acc, acc.max(), 1 - acc.min())
        accs.append(float(best_acc))
    return accs


def train(predictor, seed, device="cpu"):
    rho = torch.tensor(RHO, dtype=torch.float32, device=device)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = MixingFunction(D_LATENT, D_OBS, seed=0).to(device)
    torch.manual_seed(seed); np.random.seed(seed)
    enc = Encoder(D_OBS, D_LATENT, hidden=HIDDEN).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    for step in range(N_STEPS):
        z = torch.randn(BATCH, D_LATENT, device=device)
        eps = torch.randn(BATCH, D_LATENT, device=device)
        zp = rho * z + noise * eps
        with torch.no_grad():
            x, xp = mixing(z), mixing(zp)
        y, yp = enc(x), enc(xp)
        if predictor == "diagonal":
            w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pred = w * y
        else:
            pred = y
        loss = whitening_loss(pred, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(N_EVAL, D_LATENT, device=device)
        h_ev = enc(mixing(z_ev))
    h_np, z_np = h_ev.cpu().numpy(), z_ev.cpu().numpy()
    return {"predictor": predictor, "seed": seed,
            "full_probe_r2": full_probe_r2(h_np, z_np),
            "single_coord_r2": single_coord_r2(h_np, z_np),
            "monitor_acc": monitor_accuracy(h_np, z_np)}


def main():
    OUT = os.path.join(OUT_DIR, "downstream_results.json")
    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["predictor"], r["seed"]) for r in results}
    for predictor in ["identity", "diagonal"]:
        for seed in SEEDS:
            if (predictor, seed) in done:
                continue
            t0 = time.time()
            r = train(predictor, seed)
            results.append(r)
            print(f"  {predictor:>8s} seed={seed} | full={[round(x,2) for x in r['full_probe_r2']]} "
                  f"single={[round(x,2) for x in r['single_coord_r2']]} "
                  f"monitor={[round(x,2) for x in r['monitor_acc']]} ({time.time()-t0:.0f}s)", flush=True)
            json.dump(results, open(OUT, "w"), indent=2)
    print("\n=== summary (mean over seeds, averaged over factors) ===", flush=True)
    for predictor in ["identity", "diagonal"]:
        rs = [r for r in results if r["predictor"] == predictor]
        fp = np.mean([np.mean(r["full_probe_r2"]) for r in rs])
        sc = np.mean([np.mean(r["single_coord_r2"]) for r in rs])
        mo = np.mean([np.mean(r["monitor_acc"]) for r in rs])
        print(f"  {predictor:>8s}: full_probe_R2={fp:.3f}  single_coord_R2={sc:.3f}  monitor_acc={mo:.3f}", flush=True)
    print(f"\nSaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
