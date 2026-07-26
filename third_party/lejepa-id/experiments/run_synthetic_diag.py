"""
Fallback synthetic experiment: Identity vs Diagonal predictor on 2D OU with
nonlinear mixing. No MuJoCo pixels needed -- tests the SAME theoretical claim with
an MLP encoder. Used here because the Reacher *pixel training* pipeline exceeds the
available RAM on this 8GB machine (rendering itself works; the float32 image tensors
do not fit). This mirrors the Reacher setup: 2D anisotropic OU latent, nonlinear
observation, encoder bottlenecked to d_latent=2, SIGReg + (identity|diagonal) predictor.

Metrics:
  - r2_hz / r2_zh            : overall linear recovery (rotation-invariant)
  - r2_per_dim              : per-dim R2 via full linear regression (rotation-invariant)
  - mcc / per_axis_corr     : Hungarian-matched |corr| -- ROTATION-SENSITIVE, i.e. the
                              metric that actually distinguishes "up to rotation"
                              (identity) from "up to signed permutation" (diagonal)
  - orth_error              : Procrustes orthogonality error
  - w_final                 : learned diagonal predictor weights (should track true rho)
"""
import os, json
os.environ.setdefault("MUJOCO_GL", "glfw")
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import LinearRegression

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lejepa_id.losses import SIGReg, alignment_loss
from lejepa_id.metrics import bidirectional_r2

D_LATENT = 2
D_OBS = 10
BATCH_SIZE = 512
N_STEPS = 5000
LR = 1e-3
N_EVAL = 5000


def make_mixing(d_in, d_out, seed=0):
    """Random MLP mixing function (frozen) -- the nonlinear observation map."""
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(d_in, 64), nn.GELU(),
        nn.Linear(64, 64), nn.GELU(),
        nn.Linear(64, d_out),
    )
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def make_encoder(d_obs, d_latent, hidden=256, n_layers=4, device="cpu"):
    """MLP encoder bottlenecked to d_latent (matches Reacher CNN d_latent=2)."""
    layers = [nn.Linear(d_obs, hidden), nn.GELU()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden, hidden), nn.GELU()]
    layers.append(nn.Linear(hidden, d_latent))
    return nn.Sequential(*layers).to(device)


def per_axis_mcc(h, z):
    """Hungarian-matched mean |corr| between h-dims and z-dims. Rotation-sensitive:
    high only if each z-axis is captured by a SINGLE h-dim (permutation), not a mix."""
    d = z.shape[1]
    C = np.zeros((h.shape[1], d))
    for i in range(h.shape[1]):
        for j in range(d):
            C[i, j] = abs(np.corrcoef(h[:, i], z[:, j])[0, 1])
    ri, ci = linear_sum_assignment(-C)
    matched = C[ri, ci]
    return float(matched.mean()), matched.tolist()


def orth_error(h, z):
    d = min(z.shape[1], h.shape[1])
    Zt = (z[:, :d] - z[:, :d].mean(0)).copy()
    Zl = (h[:, :d] - h[:, :d].mean(0)).copy()
    for Z in [Zt, Zl]:
        cov = np.cov(Z, rowvar=False)
        ev, evec = np.linalg.eigh(cov)
        ev = np.maximum(ev, 1e-8)
        W = evec @ np.diag(1 / np.sqrt(ev)) @ evec.T
        Z[:] = Z @ W
    R, _ = orthogonal_procrustes(Zl, Zt)
    return float(np.linalg.norm(Zl @ R - Zt) / np.linalg.norm(Zt))


def train(rho_vec, predictor_type, seed, device="cpu"):
    rho = torch.tensor(rho_vec, dtype=torch.float32, device=device)
    noise_scale = torch.sqrt(1 - rho ** 2)

    mixing = make_mixing(D_LATENT, D_OBS).to(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    encoder = make_encoder(D_OBS, D_LATENT, hidden=256, n_layers=4, device=device)
    sigreg = SIGReg(n_slices=256).to(device)
    opt = torch.optim.Adam(encoder.parameters(), lr=LR)
    lamb = 0.01

    for step in range(N_STEPS):
        z = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        eps = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        z_prime = rho * z + noise_scale * eps
        with torch.no_grad():
            x = mixing(z)
            x_prime = mixing(z_prime)

        y = encoder(x)
        y_prime = encoder(x_prime)
        h = torch.stack([y, y_prime], dim=0)
        L_sig = sigreg(h)

        if predictor_type == "diagonal":
            w = (y * y_prime).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pred = w * y
            L_pred = (pred - y_prime).pow(2).mean()
        else:
            L_pred = alignment_loss(h)

        loss = lamb * L_sig + (1 - lamb) * L_pred
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 2000 == 0:
            print(f"  step {step}: loss={loss.item():.4f}", flush=True)

    # Evaluate
    encoder.eval()
    with torch.no_grad():
        z_eval = torch.randn(N_EVAL, D_LATENT, device=device)
        x_eval = mixing(z_eval)
        h_eval = encoder(x_eval)
        r2_zh, r2_hz = bidirectional_r2(z_eval, h_eval)

        h_np = h_eval.cpu().numpy()
        z_np = z_eval.cpu().numpy()

        # Per-dim R2 (full linear regression -> rotation-invariant)
        r2_per = []
        for i in range(D_LATENT):
            reg = LinearRegression().fit(h_np, z_np[:, i])
            r2_per.append(float(reg.score(h_np, z_np[:, i])))

        # Rotation-sensitive: Hungarian-matched per-axis |corr|
        mcc, per_axis = per_axis_mcc(h_np, z_np)
        oerr = orth_error(h_np, z_np)

        # Learned diagonal weights
        w_final = None
        if predictor_type == "diagonal":
            z2 = torch.randn(2048, D_LATENT, device=device)
            z2p = rho * z2 + noise_scale * torch.randn_like(z2)
            y2 = encoder(mixing(z2))
            y2p = encoder(mixing(z2p))
            w_final = ((y2 * y2p).mean(0) / (y2.pow(2).mean(0) + 1e-6)).cpu().tolist()

    return {
        "rho": rho_vec, "predictor": predictor_type, "seed": seed,
        "r2_hz": float(r2_hz), "r2_zh": float(r2_zh),
        "r2_per_dim": r2_per, "mcc": mcc, "per_axis_corr": per_axis,
        "orth_error": oerr, "w_final": w_final,
    }


if __name__ == "__main__":
    device = "cpu"
    results = []
    rho_conditions = [[0.95, 0.50], [0.95, 0.75], [0.95, 0.95]]
    seeds = [0, 1, 2]

    for rho_vec in rho_conditions:
        for pred in ["identity", "diagonal"]:
            for s in seeds:
                print(f"\n=== rho={rho_vec} pred={pred} seed={s} ===", flush=True)
                r = train(rho_vec, pred, s, device=device)
                results.append(r)
                print(f"  R²(h→z)={r['r2_hz']:.4f} per-dim={[round(x,3) for x in r['r2_per_dim']]} "
                      f"MCC={r['mcc']:.4f} orth={r['orth_error']:.4f} w={r['w_final']}", flush=True)

    os.makedirs("results/synthetic_diag", exist_ok=True)
    with open("results/synthetic_diag/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results to results/synthetic_diag/results.json", flush=True)
