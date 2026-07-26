"""
Synthetic identity-vs-diagonal experiment, v2 (lambda sweep).

The v1 baseline (fixed lamb=0.01) showed the diagonal predictor FAILED to break the
rotation symmetry: learned weights collapsed to ~[0.85,0.85] instead of tracking the
true anisotropic rho=[0.95,0.50]. Experiment-1's theory explains why: the diagonal
predictor only breaks rotation when combined with a STRONG whitening/Gaussianity
constraint (Exp-1 v4 used whitening weight 25x the prediction loss). At lamb=0.01 the
SIGReg term is ~100x too weak, so variances drift and the rearrangement-inequality
symmetry break never engages.

v2 sweeps lamb (SIGReg weight) so we can pick the regime where the encoder is actually
Gaussianized. Reports per-run metrics; the discriminating metric between "recovery up
to rotation" (identity) and "up to signed permutation" (diagonal) is the Hungarian-
matched per-axis correlation (MCC) and whether the learned diagonal weights track rho.
"""
import os, json, itertools
os.environ.setdefault("MUJOCO_GL", "glfw")
import numpy as np
import torch

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_synthetic_diag import train  # reuse the exact training/eval

RHO_CONDS = [[0.95, 0.50], [0.95, 0.75], [0.95, 0.95]]
LAMBS = [0.05, 0.2, 0.5]
SEEDS = [0, 1]


def main():
    import run_synthetic_diag as base
    base.N_STEPS = 4000  # a bit shorter; task is easy once reg is right
    results = []
    for rho_vec, pred, lamb, seed in itertools.product(RHO_CONDS, ["identity", "diagonal"], LAMBS, SEEDS):
        # monkeypatch lamb inside train via a wrapper: train() hardcodes lamb=0.01,
        # so we temporarily override it.
        print(f"\n=== rho={rho_vec} pred={pred} lamb={lamb} seed={seed} ===", flush=True)
        r = train_with_lamb(rho_vec, pred, seed, lamb)
        r["lamb"] = lamb
        results.append(r)
        print(f"  R²(h→z)={r['r2_hz']:.3f} per-dim={[round(x,3) for x in r['r2_per_dim']]} "
              f"MCC={r['mcc']:.3f} orth={r['orth_error']:.3f} w={r['w_final']}", flush=True)
        os.makedirs("results/synthetic_diag", exist_ok=True)
        with open("results/synthetic_diag/results_v2.json", "w") as f:
            json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results to results/synthetic_diag/results_v2.json", flush=True)


def train_with_lamb(rho_vec, predictor_type, seed, lamb, device="cpu"):
    """Copy of run_synthetic_diag.train but with a configurable lamb (SIGReg weight)."""
    import torch.nn as nn
    from scipy.optimize import linear_sum_assignment  # noqa
    from run_synthetic_diag import (make_mixing, make_encoder, per_axis_mcc,
                                     orth_error, D_LATENT, D_OBS, BATCH_SIZE, N_EVAL)
    from lejepa_id.losses import SIGReg, alignment_loss
    from lejepa_id.metrics import bidirectional_r2
    from sklearn.linear_model import LinearRegression
    import run_synthetic_diag as base
    N_STEPS = base.N_STEPS

    rho = torch.tensor(rho_vec, dtype=torch.float32, device=device)
    noise_scale = torch.sqrt(1 - rho ** 2)
    mixing = make_mixing(D_LATENT, D_OBS).to(device)
    torch.manual_seed(seed); np.random.seed(seed)
    encoder = make_encoder(D_OBS, D_LATENT, hidden=256, n_layers=4, device=device)
    sigreg = SIGReg(n_slices=256).to(device)
    opt = torch.optim.Adam(encoder.parameters(), lr=base.LR)

    for step in range(N_STEPS):
        z = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        eps = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        z_prime = rho * z + noise_scale * eps
        with torch.no_grad():
            x = mixing(z); x_prime = mixing(z_prime)
        y = encoder(x); y_prime = encoder(x_prime)
        h = torch.stack([y, y_prime], dim=0)
        L_sig = sigreg(h)
        if predictor_type == "diagonal":
            w = (y * y_prime).mean(0) / (y.pow(2).mean(0) + 1e-6)
            L_pred = ((w * y) - y_prime).pow(2).mean()
        else:
            L_pred = alignment_loss(h)
        loss = lamb * L_sig + (1 - lamb) * L_pred
        opt.zero_grad(); loss.backward(); opt.step()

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
            z2 = torch.randn(2048, D_LATENT, device=device)
            z2p = rho * z2 + noise_scale * torch.randn_like(z2)
            y2 = encoder(mixing(z2)); y2p = encoder(mixing(z2p))
            w_final = ((y2 * y2p).mean(0) / (y2.pow(2).mean(0) + 1e-6)).cpu().tolist()
    return {"rho": rho_vec, "predictor": predictor_type, "seed": seed,
            "r2_hz": float(r2_hz), "r2_zh": float(r2_zh), "r2_per_dim": r2_per,
            "mcc": mcc, "per_axis_corr": per_axis, "orth_error": oerr, "w_final": w_final}


if __name__ == "__main__":
    main()
