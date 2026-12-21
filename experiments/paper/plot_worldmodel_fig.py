"""
LeJEPA-style "world model" intuition figure (4 panels), colored by TRUE latent angle so
that a rotation of the recovered space is visible as a rotated colour wheel:

  World z   ->   Data x = g(z)   ->   Identity f(x)        ->   Diagonal f(x)
  (clean         (spiral            (LeJEPA: recovered         (ours: recovered
   wheel)         scramble)          up to ROTATION)            up to PERMUTATION = aligned)

Panels 3-4 are REAL trained encoders (whitening loss; identity vs closed-form diagonal predictor)
on anisotropic-OU pairs, so the rotation (identity) and alignment (diagonal) emerge from training.
For display we pick the orbit representative each method is defined up to: the diagonal output is
matched to z by its signed permutation; the identity output -- defined only up to rotation -- is shown
at a representative angle (the rotation is arbitrary and differs run to run). A 2D invertible spiral is
used as the mixing g so every panel is a real image of one pipeline (the main experiments use a
higher-dimensional random-MLP g).
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(REPO_ROOT / "experiments/synthetic_ou"))
from losses import whitening_loss  # noqa: E402

FIGDIR = str(REPO_ROOT / "figs")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})

DEV = "cpu"
# Safe regime (rho1^2 = 0.49 <= rho2 = 0.50): recovery is LINEAR, so f(x) is a clean rotated/
# permuted image of z. (The dangerous regime rho1^2 > rho2 would let whitening learn a nonlinear
# He2-distorted solution -- the paper's own failure mode -- which muddies the intuition panel.)
RHO = torch.tensor([0.70, 0.50])          # anisotropic AND safe (slow z1, fast z2)
NOISE = torch.sqrt(1 - RHO ** 2)
ALPHA = 1.5                                # spiral twist strength (gentler -> cleaner inversion)
CMAP = "hsv"                               # cyclic colormap on the true angle
N_EVAL = 40000
IDENT_DISPLAY_DEG = 48.0                   # representative rotation for the identity panel


def spiral(z):
    """Invertible 2D spiral mixing g: twist the angle by ALPHA * radius."""
    r = z.norm(dim=1, keepdim=True)
    ang = torch.atan2(z[:, 1:2], z[:, 0:1]) + ALPHA * r
    return torch.cat([r * torch.cos(ang), r * torch.sin(ang)], dim=1)


def make_enc(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(2, 128), torch.nn.GELU(),
        torch.nn.Linear(128, 128), torch.nn.GELU(),
        torch.nn.Linear(128, 2)).to(DEV)


def train(predictor, seed, steps=16000, bs=1024):
    enc = make_enc(seed)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    for step in range(steps):
        z = torch.randn(bs, 2, device=DEV)
        zp = RHO * z + NOISE * torch.randn(bs, 2, device=DEV)
        y, yp = enc(spiral(z)), enc(spiral(zp))
        if predictor == "diagonal":
            w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pred = w * y
        else:
            pred = y
        loss = whitening_loss(pred, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 2500 == 0:
            print(f"  [{predictor}] step {step}: loss={loss.item():.4f}", flush=True)
    return enc


def embed(enc, z):
    with torch.no_grad():
        return enc(spiral(z)).cpu().numpy()


def rotate(P, deg):
    t = np.radians(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return P @ R.T


def align_signed_perm(F, Z):
    """Return F transformed by the signed permutation that best matches Z (its identifiability
    class), so the recovered axes coincide with z1,z2 for display."""
    C = np.abs(np.array([[np.corrcoef(F[:, i], Z[:, j])[0, 1] for j in range(2)] for i in range(2)]))
    ri, ci = linear_sum_assignment(-C)
    out = np.zeros_like(F)
    for fcol, zcol in zip(ri, ci):
        s = np.sign(np.corrcoef(F[:, fcol], Z[:, zcol])[0, 1])
        out[:, zcol] = s * F[:, fcol]
    return out


def to_rotation_at(F, Z, deg):
    """F is recovered up to O(2). Undo its orthogonal part to align with z (a fair representative of
    the recovery), then apply a fixed, clearly-visible rotation `deg` -- since the identity predictor
    fixes the frame only up to an arbitrary rotation, any angle is an equally valid representative."""
    A, *_ = np.linalg.lstsq(Z, F, rcond=None)           # F ~ Z @ A,  A ~ orthogonal
    u, _, vt = np.linalg.svd(A)
    Q = u @ vt                                          # orthogonal part of the recovered map
    F_aligned = F @ Q.T                                 # ~ Z (proper chirality), keeps learned texture
    return rotate(F_aligned, deg)


def panel(ax, P, ang, title, sub=None, sub_color="#55534f"):
    ax.scatter(P[:, 0], P[:, 1], c=ang, cmap=CMAP, s=2.2, alpha=0.45,
               linewidths=0, rasterized=True)
    lim = 3.4
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=12, color="#1a1a1a", pad=6)
    if sub:
        ax.text(0.5, -0.045, sub, transform=ax.transAxes, ha="center", va="top",
                fontsize=8.8, color=sub_color, style="italic")


def main():
    torch.manual_seed(0); np.random.seed(0)
    Z = torch.randn(N_EVAL, 2)
    Zn = Z.numpy()
    ang = np.arctan2(Zn[:, 1], Zn[:, 0])
    Xn = spiral(Z).numpy()

    cache = os.path.join(FIGDIR, "_worldmodel_cache.npz")
    if os.path.exists(cache) and os.environ.get("RETRAIN") != "1":
        d = np.load(cache); Fi_raw, Fd_raw = d["Fi"], d["Fd"]
        print("loaded cached embeddings (set RETRAIN=1 to retrain)", flush=True)
    else:
        print("training diagonal predictor ...", flush=True)
        Fd_raw = embed(train("diagonal", seed=0), Z)
        print("training identity predictor ...", flush=True)
        Fi_raw = embed(train("identity", seed=1), Z)
        np.savez(cache, Fi=Fi_raw, Fd=Fd_raw)

    Fd = align_signed_perm(Fd_raw, Zn)
    Fi = to_rotation_at(Fi_raw, Zn, IDENT_DISPLAY_DEG)

    fig, axes = plt.subplots(1, 4, figsize=(11.4, 3.05))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.10, wspace=0.06)
    panel(axes[0], Zn, ang, r"World  $z$", "true factors")
    panel(axes[1], Xn, ang, r"Data  $x=g(z)$", "nonlinear scramble")
    panel(axes[2], Fi, ang, r"Identity predictor  $f(x)$",
          "recovered up to ROTATION", sub_color="#4477AA")
    panel(axes[3], Fd, ang, r"Diagonal predictor  $f(x)$",
          "recovered up to PERMUTATION", sub_color="#CC3311")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"fig_worldmodel.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved fig_worldmodel ->", FIGDIR)


if __name__ == "__main__":
    main()
