"""
Synthetic identity-vs-diagonal experiment, v3 -- using the VERIFIED Experiment-1 v4
loss structure (strong whitening + gaussianity) instead of the weak SIGReg term.

v1 (SIGReg, lamb=0.01) failed: the diagonal predictor could not break the rotation
symmetry (learned weights collapsed to ~[0.85,0.85] at rho=[0.95,0.50]) because the
SIGReg term was ~100x too weak to enforce the unit-variance/whitening that the
rearrangement-inequality symmetry break requires.

v3 uses Experiment-1 v4's proven regularizer (already verified to recover axes to
MCC~0.97): loss = MSE(pred_y, y') + 25*(cov(y)-I)^2 + 10*(kurt(y)-3)^2.
The ONLY thing that differs between conditions is the predictor:
    identity : pred_y = y            (no per-dim weight -> rotation-invariant)
    diagonal : pred_y = w (*) y      (closed-form per-dim w -> breaks rotation)

Prediction: under anisotropy (rho1 != rho2) the diagonal predictor recovers axes up to
signed permutation (high per-axis MCC, w tracks [rho1,rho2]); identity recovers only up
to rotation (low MCC). The gap should grow with the anisotropy |rho1-rho2| and vanish in
the isotropic control rho=[0.95,0.95].
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[3]

import os, json
os.environ.setdefault("MUJOCO_GL", "glfw")
import numpy as np
import torch

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(REPO_ROOT / "experiments/synthetic_ou"))  # verified v4 losses
from losses import whitening_loss, gaussianity_loss
from run_synthetic_diag import (make_mixing, make_encoder, per_axis_mcc, orth_error,
                                D_LATENT, D_OBS, BATCH_SIZE, N_EVAL)
from lejepa_id.metrics import bidirectional_r2
from sklearn.linear_model import LinearRegression

N_STEPS = 12000
LR = 1e-3
# Use WHITENING-only (rotation-INVARIANT) so ONLY the diagonal predictor can break the
# rotation symmetry. Gaussianity/kurtosis would itself break rotation and confound the
# identity-vs-diagonal comparison (verified: with gaussianity, identity also reaches
# MCC~0.95). Whitening keeps unit variance (weight 25) without providing a rotational force.
REG = "whitening"


def train(rho_vec, predictor_type, seed, device="cpu"):
    rho = torch.tensor(rho_vec, dtype=torch.float32, device=device)
    noise_scale = torch.sqrt(1 - rho ** 2)
    mixing = make_mixing(D_LATENT, D_OBS).to(device)
    torch.manual_seed(seed); np.random.seed(seed)
    # v4-matched encoder (10->64->64->2): converges cleanly; the larger 256x4 encoder
    # got stuck at the symmetric saddle for many more steps.
    encoder = make_encoder(D_OBS, D_LATENT, hidden=64, n_layers=2, device=device)
    opt = torch.optim.Adam(encoder.parameters(), lr=LR)
    loss_fn = gaussianity_loss if REG == "gaussianity" else whitening_loss

    for step in range(N_STEPS):
        z = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        eps = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        z_prime = rho * z + noise_scale * eps
        with torch.no_grad():
            x = mixing(z); x_prime = mixing(z_prime)
        y = encoder(x); y_prime = encoder(x_prime)

        if predictor_type == "diagonal":
            w = (y * y_prime).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pred_y = w * y
        else:  # identity predictor
            pred_y = y

        loss = loss_fn(pred_y, y_prime, y)   # MSE(pred,y') + 25*(cov-I)^2 [+ 10*kurt]
        opt.zero_grad(); loss.backward(); opt.step()

        if step % 2000 == 0:
            print(f"  step {step}: loss={loss.item():.4f}", flush=True)

    encoder.eval()
    with torch.no_grad():
        z_eval = torch.randn(N_EVAL, D_LATENT, device=device)
        x_eval = mixing(z_eval); h_eval = encoder(x_eval)
        r2_zh, r2_hz = bidirectional_r2(z_eval, h_eval)
        h_np = h_eval.cpu().numpy(); z_np = z_eval.cpu().numpy()
        r2_per = [float(LinearRegression().fit(h_np, z_np[:, i]).score(h_np, z_np[:, i]))
                  for i in range(D_LATENT)]
        mcc, per_axis = per_axis_mcc(h_np, z_np)
        oerr = orth_error(h_np, z_np)
        w_final = None
        if predictor_type == "diagonal":
            z2 = torch.randn(4096, D_LATENT, device=device)
            z2p = rho * z2 + noise_scale * torch.randn_like(z2)
            y2 = encoder(mixing(z2)); y2p = encoder(mixing(z2p))
            w_final = ((y2 * y2p).mean(0) / (y2.pow(2).mean(0) + 1e-6)).cpu().tolist()
    return {"rho": rho_vec, "predictor": predictor_type, "seed": seed, "reg": REG,
            "r2_hz": float(r2_hz), "r2_zh": float(r2_zh), "r2_per_dim": r2_per,
            "mcc": mcc, "per_axis_corr": per_axis, "orth_error": oerr, "w_final": w_final}


if __name__ == "__main__":
    OUT = "results/synthetic_diag/results_v3.json"
    os.makedirs("results/synthetic_diag", exist_ok=True)
    # Resume: load any existing results and skip finished (rho,pred,seed) cells so the
    # sweep survives the environment's periodic background-job kills.
    results = []
    if os.path.exists(OUT):
        with open(OUT) as f:
            results = json.load(f)
    done = {(tuple(round(x, 2) for x in r["rho"]), r["predictor"], r["seed"]) for r in results}

    # Denser anisotropy grid (rho1=0.95 fixed): Δρ = 0.45,0.40,0.30,0.20,0.10,0.00
    rho_conditions = [[0.95, 0.50], [0.95, 0.55], [0.95, 0.65],
                      [0.95, 0.75], [0.95, 0.85], [0.95, 0.95]]
    seeds = [0, 1, 2, 3, 4]
    total = len(rho_conditions) * 2 * len(seeds)
    for rho_vec in rho_conditions:
        for pred in ["identity", "diagonal"]:
            for s in seeds:
                key = (tuple(round(x, 2) for x in rho_vec), pred, s)
                if key in done:
                    continue
                print(f"\n=== rho={rho_vec} pred={pred} seed={s} "
                      f"({len(results)}/{total} done) ===", flush=True)
                r = train(rho_vec, pred, s)
                results.append(r)
                print(f"  R²(h→z)={r['r2_hz']:.3f} per-dim={[round(x,3) for x in r['r2_per_dim']]} "
                      f"MCC={r['mcc']:.3f} orth={r['orth_error']:.3f} w={r['w_final']}", flush=True)
                with open(OUT, "w") as f:
                    json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results to {OUT}", flush=True)
