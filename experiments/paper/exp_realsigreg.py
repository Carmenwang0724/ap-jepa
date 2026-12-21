"""
Experiment (SIGReg robustness): confirm the phase-transition fix holds with the REAL upstream
SIGReg (sliced characteristic-function test), not only the (kurt-3)^2 surrogate used in v4.
This closes the gap between the theoretical claim ("full Gaussianity excludes the He2 family")
and the experimental knob.

Diagonal predictor throughout; LeakyReLU mixing (which exposes the harmonic). rho2=0.7,
sweep rho1 across the threshold. Compare:
  whitening        : MSE(pred,y') + 25*(cov-I)^2/d               (rotation-invariant, spoiler-prone)
  whitening+SIGReg : whitening + lam_sig * SIGReg([y,y'])        (real sliced-CF Gaussianity)
Metric: per-axis MCC and He2 content (corr^2 of the z2-matched output with z1^2-1).
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np
import torch

SYN = str(REPO_ROOT / "experiments/synthetic_ou")
UP = str(REPO_ROOT / "third_party/lejepa-id/experiments")
sys.path.insert(0, SYN); sys.path.insert(0, UP)
from data import MixingFunction        # noqa: E402
from models import Encoder             # noqa: E402
from losses import whitening_loss      # noqa: E402
from evaluate import compute_mcc, hermite_content  # noqa: E402
from lejepa_id.losses import SIGReg    # noqa: E402  (real sliced-CF test)

OUT_DIR = str(REPO_ROOT / "results/paper/realsigreg")
os.makedirs(OUT_DIR, exist_ok=True)

D_LATENT, D_OBS = 2, 10
RHO2 = 0.70
RHO1S = [0.90, 0.95]   # the clearly-dangerous configs where whitening collapses
SEEDS = [42, 123, 456]
BATCH, N_STEPS, LR, N_EVAL, HIDDEN = 512, 12000, 1e-3, 10000, 64
LAM_SIG = 5.0     # scale SIGReg to be comparable to the 10*(kurt-3)^2 term used in v4
N_SLICES = 32     # cheaper than upstream default (256); enough to detect He2 non-Gaussianity


def train(rho1, method, seed, device="cpu"):
    rho = torch.tensor([rho1, RHO2], dtype=torch.float32, device=device)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = MixingFunction(D_LATENT, D_OBS, seed=0).to(device)
    torch.manual_seed(seed); np.random.seed(seed)
    enc = Encoder(D_OBS, D_LATENT, hidden=HIDDEN).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    sig = SIGReg(n_slices=N_SLICES).to(device) if method == "sigreg" else None
    for step in range(N_STEPS):
        z = torch.randn(BATCH, D_LATENT, device=device)
        eps = torch.randn(BATCH, D_LATENT, device=device)
        zp = rho * z + noise * eps
        with torch.no_grad():
            x, xp = mixing(z), mixing(zp)
        y, yp = enc(x), enc(xp)
        w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
        pred = w * y
        loss = whitening_loss(pred, yp, y)
        if sig is not None:
            loss = loss + LAM_SIG * sig(torch.stack([y, yp], dim=0))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(N_EVAL, D_LATENT, device=device)
        h_ev = enc(mixing(z_ev))
        mcc, _, _ = compute_mcc(h_ev, z_ev)
        hc = hermite_content(h_ev, z_ev)
    return {"rho1": rho1, "method": method, "seed": seed, "mcc": float(mcc),
            "he2_content": hc["he2_content"]}


def main():
    OUT = os.path.join(OUT_DIR, "realsigreg_results.json")
    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["rho1"], r["method"], r["seed"]) for r in results}
    for rho1 in RHO1S:
        for method in ["whitening", "sigreg"]:
            for seed in SEEDS:
                if (rho1, method, seed) in done:
                    continue
                t0 = time.time()
                r = train(rho1, method, seed)
                results.append(r)
                print(f"rho1={rho1} {method:>9s} seed={seed} | MCC={r['mcc']:.3f} "
                      f"He2={r['he2_content']:.3f} ({time.time()-t0:.0f}s)", flush=True)
                json.dump(results, open(OUT, "w"), indent=2)
    print("\n=== summary (mean over seeds) ===", flush=True)
    for rho1 in RHO1S:
        row = f"rho1={rho1}: "
        for method in ["whitening", "sigreg"]:
            ms = [r["mcc"] for r in results if r["rho1"] == rho1 and r["method"] == method]
            hs = [r["he2_content"] for r in results if r["rho1"] == rho1 and r["method"] == method]
            if ms: row += f"{method} MCC={np.mean(ms):.3f} He2={np.mean(hs):.3f}  "
        print(row, flush=True)


if __name__ == "__main__":
    main()
