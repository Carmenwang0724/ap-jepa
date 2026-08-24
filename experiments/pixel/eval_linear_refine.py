"""Linear refinement on the frozen d=32 encoders: can a closed-form second
stage restore per-factor READABILITY without losing coverage?

Predictions R1-R3 are registered in AUDIT.md before this ran. The stage is the
theory's unconditional scope (linear map on a frozen backbone): whiten the
32-dim embedding on the fit split, symmetrize the lag-DELTA cross-covariance,
eigendecompose, and grade single-coordinate readout in the eigenbasis. The
IDENTITY arm gets the identical refit as a control, plus the obliqueness
measurement: pairwise |cos| among the factors' probe directions in whitened
space. A rotation can align factor directions onto axes only if those
directions are near-orthogonal to begin with.

    CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python eval_linear_refine.py
"""
import glob
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from dm_control import suite
from sklearn.linear_model import LinearRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_aligned_exam import rollout, split_by_episode, QPOS   # noqa: E402
for _c in [os.path.join(HERE, "..", "..", "third_party", "lejepa-id", "experiments")]:
    if os.path.isdir(os.path.join(_c, "lejepa_id")):
        sys.path.insert(0, os.path.abspath(_c))
from lejepa_id.models import make_cnn_encoder                   # noqa: E402

VISIBLE = [1, 2, 3, 4, 5, 6, 7, 8]
DELTA = 11
PATTERN = "results/pixel/cellIIIP/cellIIIP_*_sigreg_lamb=0.1_*_d=32"


def zca(X):
    mu = X.mean(0)
    C = np.cov((X - mu).T) + 1e-6 * np.eye(X.shape[1])
    vals, vecs = np.linalg.eigh(C)
    W = vecs @ np.diag(vals ** -0.5) @ vecs.T
    return mu, W


def refit(h, ep, tr_mask):
    """Whiten on fit split, eigendecompose symmetrized lag-DELTA cross-cov."""
    mu, W = zca(h[tr_mask])
    hw = (h - mu) @ W.T
    num = np.zeros((h.shape[1], h.shape[1]))
    cnt = 0
    for e in np.unique(ep[tr_mask]):
        x = hw[(ep == e) & tr_mask]
        if len(x) <= DELTA:
            continue
        num += x[:-DELTA].T @ x[DELTA:]
        cnt += len(x) - DELTA
    M = num / cnt
    M = (M + M.T) / 2
    vals, Q = np.linalg.eigh(M)
    order = np.argsort(-vals ** 2)                 # sort by rho^2
    return hw @ Q[:, order], vals[order]


def grade_single(g, z, tr, ev):
    out = {}
    for k in VISIBLE:
        best = -np.inf
        for j in range(g.shape[1]):
            r = LinearRegression().fit(g[tr, j:j + 1], z[tr, k])
            best = max(best, r.score(g[ev, j:j + 1], z[ev, k]))
        out[k] = float(best)
    return out


def probe_and_dirs(h, z, tr, ev, mu, W):
    """Probe R2 per factor plus the factor DIRECTIONS in whitened space."""
    hw_tr = (h[tr] - mu) @ W.T
    hw_ev = (h[ev] - mu) @ W.T
    probes, dirs = {}, []
    for k in VISIBLE:
        reg = LinearRegression().fit(hw_tr, z[tr, k])
        probes[k] = float(reg.score(hw_ev, z[ev, k]))
        v = reg.coef_ / (np.linalg.norm(reg.coef_) + 1e-12)
        dirs.append(v)
    D = np.array(dirs)
    cos = np.abs(D @ D.T)
    off = cos[~np.eye(len(D), dtype=bool)]
    return probes, float(off.mean())


def main():
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    ckpts = sorted(glob.glob(os.path.join(repo, PATTERN, "checkpoint.pt")))
    ckpts = [c for c in ckpts if 5 <= int(c.split("seed=")[1].split("_")[0]) <= 14]
    print(f"{len(ckpts)} cert checkpoints")

    env = suite.load("cheetah", "run")
    F, QP, EP = [], [], []
    for e in range(32):
        f, qp = rollout(env, np.random.default_rng(999_000 + e), 250)
        F.append(f); QP.append(qp); EP.append(np.full(len(f), e))
    F, QP, EP = map(np.concatenate, (F, QP, EP))
    tr, ev = split_by_episode(EP)
    tr_mask = np.zeros(len(EP), bool); tr_mask[tr] = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for ck_path in ckpts:
        run = os.path.basename(os.path.dirname(ck_path))
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        enc = make_cnn_encoder(d_latent=ck["d_latent"], device=device)
        enc.load_state_dict(ck["encoder_state_dict"]); enc.eval()
        mean = np.asarray(ck["mean"], np.float32); std = np.asarray(ck["std"], np.float32) + 1e-6
        x = (F.astype(np.float32) / 255.0 - mean[None, :, None, None]) / std[None, :, None, None]
        with torch.no_grad():
            h = torch.cat([enc(torch.from_numpy(x[i:i + 256]).to(device)).cpu()
                           for i in range(0, len(x), 256)]).numpy().astype(np.float64)

        raw_single = grade_single(h, QP, tr, ev)
        mu, W = zca(h[tr_mask])
        probes, obliq = probe_and_dirs(h, QP, tr, ev, mu, W)
        g, spec = refit(h, EP, tr_mask)
        ref_single = grade_single(g, QP, tr, ev)
        rec = dict(run=run, seed=int(run.split("seed=")[1].split("_")[0]),
                   pred=("diagonal" if "diagonal" in run else "identity"),
                   probe=probes, raw_single=raw_single, refit_single=ref_single,
                   obliqueness=obliq, spectrum_top=[float(v) for v in spec[:6]])
        out.append(rec)
        rz = ref_single[1]
        print(f"{run}: rootz raw {raw_single[1]:.3f} -> refit {rz:.3f}"
              f"  obliq {obliq:.3f}")

    dst = os.path.join(repo, "results/pixel/cellIIIP/linear_refine.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("->", dst)


if __name__ == "__main__":
    main()
