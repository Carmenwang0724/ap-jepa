"""
Experiment S (SFA baseline): pre-empt the "isn't this just Slow Feature Analysis?" reflex.

Two things this shows, on the SAME anisotropic-OU observations used by our LeJEPA experiments:

1. SFA *can* break rotation classically (it orders features by slowness), so recovering axes
   is possible with a slow-feature method. But this is a SEPARATE closed-form pipeline on a
   hand-chosen nonlinear expansion -- it is NOT the JEPA objective. The actual LeJEPA loss
   with an identity predictor is rotation-INVARIANT and does NOT order the axes (our main
   result). So "LeJEPA != SFA": our contribution is the *architectural* fix (a diagonal
   predictor) that gives the JEPA objective the axis-selection SFA gets structurally.

2. Polynomial SFA suffers the SAME He2 harmonics failure we analyze: in the dangerous regime
   rho1^2 > rho2, the slow feature He2(z1) out-ranks z2, so poly-SFA extracts the harmonic
   instead of the second true source (high He2 content, low MCC) -- exactly the spoiler that
   defeats whitening-only LeJEPA. This connects our threshold rho1^2=rho2 to the classical
   SFA harmonics problem and shows the failure is method-independent; our Gaussianity fix is
   what resolves it.

Closed-form SFA (pair-based): expand phi(x); whiten; the slowest features are the smallest
eigenvectors of Cov(phi(x') - phi(x)) in whitened coordinates.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json
import numpy as np
import torch

SYN = str(REPO_ROOT / "experiments/synthetic_ou")
sys.path.insert(0, SYN)
from data import MixingFunction        # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

OUT_DIR = str(REPO_ROOT / "results/paper/sfa")
os.makedirs(OUT_DIR, exist_ok=True)

D_LATENT, D_OBS = 2, 10
N = 40000


def poly2_features(x):
    """Degree-<=2 polynomial expansion: [x_i] + [x_i^2] + [x_i x_j, i<j]. mean-centered later."""
    n, d = x.shape
    feats = [x]
    feats.append(x ** 2)
    cross = []
    for i in range(d):
        for j in range(i + 1, d):
            cross.append((x[:, i] * x[:, j])[:, None])
    if cross:
        feats.append(np.concatenate(cross, 1))
    return np.concatenate(feats, 1)


def sfa(phi, phi_p, n_out, eps=1e-5):
    """Pair-based SFA. Returns slow features (N, n_out) for phi (the first view)."""
    mu = phi.mean(0)
    Phi = phi - mu
    Php = phi_p - mu
    C0 = (Phi.T @ Phi) / len(Phi)
    # whiten with eigendecomposition (regularized)
    ev, V = np.linalg.eigh(C0)
    keep = ev > eps
    ev, V = ev[keep], V[:, keep]
    W = V @ np.diag(1.0 / np.sqrt(ev))       # whitening matrix (d_feat, r)
    Yw = Phi @ W                              # whitened features
    Ywp = Php @ W
    dY = Ywp - Yw
    Cdot = (dY.T @ dY) / len(dY)
    dv, U = np.linalg.eigh(Cdot)              # ascending -> smallest = slowest
    slow = Yw @ U[:, :n_out]                  # (N, n_out)
    return slow


def per_axis_mcc(h, z):
    a, b = h.shape[1], z.shape[1]
    C = np.zeros((a, b))
    for i in range(a):
        for j in range(b):
            C[i, j] = abs(np.corrcoef(h[:, i], z[:, j])[0, 1])
    ri, ci = linear_sum_assignment(-C)
    return float(C[ri, ci].mean()), ci, ri


def he2_content(slow, z):
    """corr^2 between the slow feature matched to z2 and He2(z1)=z1^2-1."""
    mcc, ci, ri = per_axis_mcc(slow, z)
    he2 = z[:, 0] ** 2 - 1.0
    # find which slow feature is matched to z-axis 1 (z2)
    order = {c: r for r, c in zip(ri, ci)}
    if 1 in order:
        f = order[1]
        return float(np.corrcoef(slow[:, f], he2)[0, 1] ** 2), mcc
    return 0.0, mcc


def run(rho, mixing_seed=0):
    rho = np.array(rho)
    mixing = MixingFunction(D_LATENT, D_OBS, seed=mixing_seed)
    z = np.random.randn(N, D_LATENT).astype(np.float32)
    eps = np.random.randn(N, D_LATENT).astype(np.float32)
    zp = (rho * z + np.sqrt(1 - rho ** 2) * eps).astype(np.float32)
    with torch.no_grad():
        x = mixing(torch.tensor(z, dtype=torch.float32)).numpy()
        xp = mixing(torch.tensor(zp, dtype=torch.float32)).numpy()
    out = {"rho": rho.tolist(), "dangerous": bool(rho[0] ** 2 > rho[1])}
    # linear SFA
    sl = sfa(x, xp, D_LATENT)
    he2_lin, mcc_lin = he2_content(sl, z)
    out["linear_sfa"] = {"mcc": mcc_lin, "he2": he2_lin}
    # poly2 SFA
    pl = sfa(poly2_features(x), poly2_features(xp), D_LATENT)
    he2_poly, mcc_poly = he2_content(pl, z)
    out["poly2_sfa"] = {"mcc": mcc_poly, "he2": he2_poly}
    return out


def main():
    np.random.seed(0); torch.manual_seed(0)
    regimes = [
        ("safe",       [0.70, 0.50]),   # rho1^2=0.49 < 0.50
        ("boundary",   [0.837, 0.70]),  # rho1^2 ~ 0.70 = rho2 (critical)
        ("dangerous1", [0.90, 0.60]),   # rho1^2=0.81 > 0.60
        ("dangerous2", [0.95, 0.60]),   # rho1^2=0.9025 > 0.60
        ("dangerous3", [0.95, 0.50]),   # strongly dangerous (matches main Exp-1 anisotropy)
    ]
    results = []
    for name, rho in regimes:
        # average over 3 mixing seeds for stability
        accs = {"linear_sfa": {"mcc": [], "he2": []}, "poly2_sfa": {"mcc": [], "he2": []}}
        dang = None
        for ms in range(3):
            r = run(rho, mixing_seed=ms)
            dang = r["dangerous"]
            for k in ("linear_sfa", "poly2_sfa"):
                accs[k]["mcc"].append(r[k]["mcc"]); accs[k]["he2"].append(r[k]["he2"])
        row = {"regime": name, "rho": rho, "dangerous": dang}
        for k in ("linear_sfa", "poly2_sfa"):
            row[k] = {"mcc_mean": float(np.mean(accs[k]["mcc"])), "mcc_std": float(np.std(accs[k]["mcc"])),
                      "he2_mean": float(np.mean(accs[k]["he2"])), "he2_std": float(np.std(accs[k]["he2"]))}
        results.append(row)
        print(f"[{name:>10s}] rho={rho} dangerous={dang} | "
              f"linSFA MCC={row['linear_sfa']['mcc_mean']:.3f} He2={row['linear_sfa']['he2_mean']:.3f} | "
              f"polySFA MCC={row['poly2_sfa']['mcc_mean']:.3f} He2={row['poly2_sfa']['he2_mean']:.3f}", flush=True)
    json.dump(results, open(os.path.join(OUT_DIR, "sfa_results.json"), "w"), indent=2)
    print(f"\nSaved -> {OUT_DIR}/sfa_results.json", flush=True)


if __name__ == "__main__":
    main()
