"""
Experiment (no-oracle advantage over regularizer-side fixes like FGP): the diagonal predictor
recovers axes by LEARNING the autocorrelation spectrum from data, matching an oracle that is GIVEN
the true spectrum -- without needing it. This differentiates the predictor route from concurrent
regularizer-side approaches (Wei 2026, LeJEPA-FGP) that require the target kernel to match the true
latent kernel.

Safe regime rho=[0.70,0.50], nonlinear mixing, whitening reg. Three conditions:
  identity        : pred = y                          (rotation-limited)
  diagonal-learned: pred = w*y, w = <y y'>/<y^2>      (spectrum learned from data; ours)
  diagonal-oracle : pred = diag(rho_true)*y           (spectrum handed in; upper bound / FGP analogue)
Metric: Hungarian per-axis MCC. Expect learned ~ oracle >> identity.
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
from evaluate import compute_mcc       # noqa: E402

OUT_DIR = str(REPO_ROOT / "results/paper/oracle")
os.makedirs(OUT_DIR, exist_ok=True)

RHO = [0.70, 0.50]
D_LATENT, D_OBS = 2, 10
HIDDEN, BATCH, N_STEPS, LR, N_EVAL = 64, 512, 12000, 1e-3, 10000
SEEDS = [0, 1, 2, 3, 4]


def train(cond, seed, device="cpu"):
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
        if cond == "identity":
            pred = y
        elif cond == "diagonal-learned":
            w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pred = w * y
        elif cond == "diagonal-oracle":
            pred = rho * y                      # w fixed to the TRUE spectrum
        loss = whitening_loss(pred, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(N_EVAL, D_LATENT, device=device)
        mcc, _, _ = compute_mcc(enc(mixing(z_ev)), z_ev)
    return {"cond": cond, "seed": seed, "mcc": float(mcc)}


def main():
    OUT = os.path.join(OUT_DIR, "oracle_results.json")
    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["cond"], r["seed"]) for r in results}
    for cond in ["identity", "diagonal-learned", "diagonal-oracle"]:
        for seed in SEEDS:
            if (cond, seed) in done:
                continue
            t0 = time.time()
            r = train(cond, seed)
            results.append(r)
            print(f"{cond:>16s} seed={seed} | MCC={r['mcc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
            json.dump(results, open(OUT, "w"), indent=2)
    print("\n=== summary ===", flush=True)
    for cond in ["identity", "diagonal-learned", "diagonal-oracle"]:
        ms = [r["mcc"] for r in results if r["cond"] == cond]
        if ms:
            print(f"  {cond:>16s}: MCC={np.mean(ms):.3f} +/- {np.std(ms):.3f}", flush=True)
    print(f"\nSaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
