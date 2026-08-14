"""Test the degenerate-block hypothesis on cheetah. Zero retraining.

The measured spectrum has two near-degenerate pairs at delta=11:
    bthigh 0.4004 / fshin 0.3991   gap 0.0013
    bfoot  0.2980 / bshin 0.2837   gap 0.0142
and one well-isolated factor, rootz, sitting 0.2260 below rooty and 0.2260
above bthigh.

The theorem buys permutation identifiability through the spectral gap
G = (rho_i - rho_j)(w_i - w_j); inside a degenerate block G -> 0 and the
theory makes no claim, so the block's 2D SUBSPACE should still be recovered
while the individual axes inside it are an arbitrary rotation. That is a sharp,
falsifiable prediction and this script tests it:

    for a degenerate pair, subspace R2 >> the individual single-coord R2s,
    and the two individual scores should be unbalanced (one absorbs the block)

Controls: the same measurement on a well-separated pair, where subspace and
individual scores should be close, and on the identity arm, which should show
no such structure because it never concentrates onto axes at all.

    CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python eval_block_subspace.py
"""
import glob
import itertools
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

IDX = {n: i for i, n in enumerate(QPOS)}
PAIRS = [("bthigh", "fshin",  "degenerate, gap 0.0013"),
         ("bfoot",  "bshin",  "near-degenerate, gap 0.0142"),
         ("rootz",  "bthigh", "CONTROL well separated, gap 0.2260"),
         ("rootz",  "ffoot",  "CONTROL well separated, gap 0.3878")]


def single_r2(h, z, k, tr, ev):
    best = -np.inf
    for j in range(h.shape[1]):
        r = LinearRegression().fit(h[tr, j:j + 1], z[tr, k])
        best = max(best, r.score(h[ev, j:j + 1], z[ev, k]))
    return float(best)


def pair_subspace_r2(h, z, dims, tr, ev):
    """Best 2-coordinate joint predictor of the pair: rotation-blind inside it."""
    best = -np.inf
    for j1, j2 in itertools.combinations(range(h.shape[1]), 2):
        reg = LinearRegression().fit(h[tr][:, [j1, j2]], z[tr][:, dims])
        best = max(best, reg.score(h[ev][:, [j1, j2]], z[ev][:, dims]))
    return float(best)


def main():
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    ckpts = sorted(glob.glob(os.path.join(
        repo, "results/pixel/cellIIIP/cellIIIP_*_sigreg_lamb=0.5_*_d=8/checkpoint.pt")))
    env = suite.load("cheetah", "run")
    F, QP, EP = [], [], []
    for e in range(32):
        f, qp = rollout(env, np.random.default_rng(1_222_000 + e), 250)
        F.append(f); QP.append(qp); EP.append(np.full(len(f), e))
    F, QP, EP = map(np.concatenate, (F, QP, EP))
    tr, ev = split_by_episode(EP)
    print(f"{len(ckpts)} checkpoints, {len(F)} frames")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for ck_path in ckpts:
        run = os.path.basename(os.path.dirname(ck_path))
        seed = int(run.split("seed=")[1].split("_")[0])
        if not (5 <= seed <= 14):
            continue
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        enc = make_cnn_encoder(d_latent=ck["d_latent"], device=device)
        enc.load_state_dict(ck["encoder_state_dict"]); enc.eval()
        mean = np.asarray(ck["mean"], np.float32); std = np.asarray(ck["std"], np.float32) + 1e-6
        x = (F.astype(np.float32) / 255.0 - mean[None, :, None, None]) / std[None, :, None, None]
        with torch.no_grad():
            h = torch.cat([enc(torch.from_numpy(x[i:i + 256]).to(device)).cpu()
                           for i in range(0, len(x), 256)]).numpy()
        rec = dict(run=run, seed=seed,
                   pred=("diagonal" if "diagonal" in run else "identity"), pairs={})
        for a, b, note in PAIRS:
            ia, ib = IDX[a], IDX[b]
            rec["pairs"][f"{a}|{b}"] = dict(
                note=note,
                sub=pair_subspace_r2(h, QP, [ia, ib], tr, ev),
                single_a=single_r2(h, QP, ia, tr, ev),
                single_b=single_r2(h, QP, ib, tr, ev))
        out.append(rec)
        print(f"  {run} done")

    dst = os.path.join(repo, "results/pixel/cellIIIP/block_subspace.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("->", dst)


if __name__ == "__main__":
    main()
