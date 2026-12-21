"""
Experiment N (dimensionality): does the diagonal predictor break the rotation barrier
beyond 2D? Confirms the n-D rearrangement-inequality argument (Sec 4, general-n): with a
strictly ordered rho spectrum, a diagonal predictor + rotation-invariant (whitening)
regularizer recovers ALL axes up to signed permutation, while an identity predictor stays
up-to-rotation.

Setup mirrors the verified 2D identity-vs-diagonal experiment (whitening loss, small
10*n->64->64->n encoder, closed-form per-dim predictor). rho spectrum is chosen in the
SAFE regime (rho_max^2 <= rho_min) so there is no Hermite spoiler -- the ONLY symmetry
breaker is the predictor, isolating the dimensionality question.

Reuses the verified modules in experiments/synthetic_ou/.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np
import torch

SYN = str(REPO_ROOT / "experiments/synthetic_ou")
sys.path.insert(0, SYN)
from data import MixingFunction          # noqa: E402
from models import Encoder               # noqa: E402
from losses import whitening_loss        # noqa: E402
from evaluate import compute_mcc         # noqa: E402

OUT_DIR = str(REPO_ROOT / "results/paper/ndim")
os.makedirs(OUT_DIR, exist_ok=True)

BATCH = 512
N_STEPS = 15000
LR = 1e-3
N_EVAL = 10000
HIDDEN = 64
OBS_PER_DIM = 8
SEEDS = [0, 1, 2]


def rho_spectrum(n):
    """Evenly spaced descending spectrum in [0.5, 0.70] -> always safe (rho_max^2=0.49<0.5)."""
    return list(np.linspace(0.70, 0.50, n))


def per_axis_from_corr(h_np, z_np):
    """Hungarian-matched per-axis |corr| list (rotation-sensitive)."""
    n = z_np.shape[1]
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C[i, j] = abs(np.corrcoef(h_np[:, i], z_np[:, j])[0, 1])
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-C)
    return C[ri, ci], ri, ci


def train(n, predictor, seed, device="cpu"):
    rhos = rho_spectrum(n)
    rho_t = torch.tensor(rhos, dtype=torch.float32, device=device)
    noise = torch.sqrt(1 - rho_t ** 2)
    d_obs = OBS_PER_DIM * n
    mixing = MixingFunction(n, d_obs, seed=0).to(device)

    torch.manual_seed(seed); np.random.seed(seed)
    enc = Encoder(d_obs, n, hidden=HIDDEN).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)

    for step in range(N_STEPS):
        z = torch.randn(BATCH, n, device=device)
        eps = torch.randn(BATCH, n, device=device)
        zp = rho_t * z + noise * eps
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
        z_ev = torch.randn(N_EVAL, n, device=device)
        h_ev = enc(mixing(z_ev))
        mcc, _, _ = compute_mcc(h_ev, z_ev)
        h_np, z_np = h_ev.cpu().numpy(), z_ev.cpu().numpy()
        per_axis, ri, ci = per_axis_from_corr(h_np, z_np)
        w_final = None
        if predictor == "diagonal":
            z2 = torch.randn(4096, n, device=device)
            z2p = rho_t * z2 + noise * torch.randn_like(z2)
            y2, y2p = enc(mixing(z2)), enc(mixing(z2p))
            w_final = ((y2 * y2p).mean(0) / (y2.pow(2).mean(0) + 1e-6)).cpu().tolist()
    return {"n": n, "predictor": predictor, "seed": seed, "rhos": rhos,
            "mcc": float(mcc), "per_axis": per_axis.tolist(),
            "w_final": w_final}


def main():
    OUT = os.path.join(OUT_DIR, "ndim_results.json")
    results = []
    if os.path.exists(OUT):
        results = json.load(open(OUT))
    done = {(r["n"], r["predictor"], r["seed"]) for r in results}
    total = 4 * 2 * len(SEEDS)  # n in {2,3,4,5}
    for n in [2, 3, 4, 5]:
        for predictor in ["identity", "diagonal"]:
            for seed in SEEDS:
                if (n, predictor, seed) in done:
                    continue
                t0 = time.time()
                r = train(n, predictor, seed)
                results.append(r)
                wf = [round(x, 3) for x in r["w_final"]] if r["w_final"] else None
                print(f"[{len(results):2d}/{total}] n={n} {predictor:>8s} seed={seed} | "
                      f"MCC={r['mcc']:.3f} per_axis={[round(x,2) for x in r['per_axis']]} "
                      f"w={wf} ({time.time()-t0:.0f}s)", flush=True)
                json.dump(results, open(OUT, "w"), indent=2)
    # summary
    print("\n=== summary (mean MCC over seeds) ===", flush=True)
    for n in [2, 3, 4, 5]:
        for predictor in ["identity", "diagonal"]:
            ms = [r["mcc"] for r in results if r["n"] == n and r["predictor"] == predictor]
            if ms:
                print(f"  n={n} {predictor:>8s}: MCC={np.mean(ms):.3f} +/- {np.std(ms):.3f}", flush=True)
    print(f"\nSaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
