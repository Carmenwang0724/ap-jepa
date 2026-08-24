"""Full-pose regrade of the IIIP checkpoints: all nine qpos DOFs, per factor.

EXPLORATORY appendix analysis, registered without a pass bar: the question is
not "does cheetah certify" (that bar was missed and stands missed) but "WHICH
individual factors does each arm recover and concentrate, when every visible
DOF is graded". rootx stays in the table as a negative control: the tracking
camera erases it, so its probe should sit at or below zero.

Zero retraining. Frames are fresh plain-floor rollouts; grading is per factor:
probe R2 (episode split), best single-coordinate R2, and the factor's matched
axis correlation from the square 8x8 Hungarian assignment over the visible
DOFs, plus the conditioned gate at n=8 for the global verdict.

    CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python eval_fullpose.py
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
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_aligned_exam import rollout, split_by_episode, QPOS   # noqa: E402
from train_cell import conditioned_alignment                    # noqa: E402
for _c in [os.path.join(HERE, "..", "..", "third_party", "lejepa-id", "experiments")]:
    if os.path.isdir(os.path.join(_c, "lejepa_id")):
        sys.path.insert(0, os.path.abspath(_c))
from lejepa_id.models import make_cnn_encoder                   # noqa: E402

VISIBLE = [1, 2, 3, 4, 5, 6, 7, 8]      # everything but rootx
CONTROL = 0                              # rootx: erased by the tracking camera


def grade(h, z, ep, seed):
    tr, ev = split_by_episode(ep)
    dims = VISIBLE + [CONTROL]
    per, single = {}, {}
    for k in dims:
        reg = LinearRegression().fit(h[tr], z[tr, k])
        per[k] = float(reg.score(h[ev], z[ev, k]))
        best = -np.inf
        for j in range(h.shape[1]):
            r = LinearRegression().fit(h[tr, j:j + 1], z[tr, k])
            best = max(best, r.score(h[ev, j:j + 1], z[ev, k]))
        single[k] = float(best)
    hs = (h[ev] - h[ev].mean(0)) / (h[ev].std(0) + 1e-8)
    zv = z[ev][:, VISIBLE]
    zs = (zv - zv.mean(0)) / (zv.std(0) + 1e-8)
    C = np.abs(hs.T @ zs) / len(hs)                 # 8 coords x 8 factors
    rows, cols = linear_sum_assignment(-C)
    axis_corr = {VISIBLE[c]: float(C[r, c]) for r, c in zip(rows, cols)}
    axis_coord = {VISIBLE[c]: int(r) for r, c in zip(rows, cols)}
    mcc = float(np.mean([axis_corr[k] for k in VISIBLE]))
    per_in = []
    for k in VISIBLE:
        reg = LinearRegression().fit(h[ev], z[ev, k])
        per_in.append(float(reg.score(h[ev], z[ev, k])))
    gate = conditioned_alignment(per_in, mcc, seed=seed, n_latent=h.shape[1])
    return dict(probe=per, single=single, axis_corr=axis_corr,
                axis_coord=axis_coord, mcc=mcc,
                alignment=gate["alignment"], p=gate["p_sim"])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern",
                    default="results/pixel/cellIIIP/cellIIIP_*_sigreg_lamb=0.5_*_d=8")
    ap.add_argument("--out", default="fullpose_exam.json")
    args = ap.parse_args()
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    ckpts = sorted(glob.glob(os.path.join(repo, args.pattern, "checkpoint.pt")))
    print(f"{len(ckpts)} checkpoints match {args.pattern}")

    # Fixed task seed: without it env.reset() draws initial states from an
    # OS-entropy RandomState, so every invocation grades on DIFFERENT frames
    # and gate p-values carry cross-batch variance (found 2026-08-24: the
    # identity arm's rejection count moved 2/10 -> 4/10 between batches).
    env = suite.load("cheetah", "run", task_kwargs={"random": 424242})
    F, QP, EP = [], [], []
    for e in range(32):
        f, qp = rollout(env, np.random.default_rng(999_000 + e), 250)
        F.append(f); QP.append(qp); EP.append(np.full(len(f), e))
    F, QP, EP = map(np.concatenate, (F, QP, EP))
    print(f"rendered {len(F)} plain-floor frames")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for ck_path in ckpts:
        run = os.path.basename(os.path.dirname(ck_path))
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        enc = make_cnn_encoder(d_latent=ck["d_latent"], device=device)
        enc.load_state_dict(ck["encoder_state_dict"])
        enc.eval()
        mean = np.asarray(ck["mean"], np.float32)
        std = np.asarray(ck["std"], np.float32) + 1e-6
        x = (F.astype(np.float32) / 255.0 - mean[None, :, None, None]) / std[None, :, None, None]
        with torch.no_grad():
            h = torch.cat([enc(torch.from_numpy(x[i:i + 256]).to(device)).cpu()
                           for i in range(0, len(x), 256)]).numpy()
        seed = int(run.split("seed=")[1].split("_")[0])
        rec = dict(run=run,
                   pred=("diagonal" if "diagonal" in run else "identity"),
                   seed=seed, **grade(h, QP, EP, seed))
        out.append(rec)
        print(f"{run}: mcc8={rec['mcc']:.3f} align={rec['alignment']:.2f} "
              f"p={rec['p']:.4f} rootz_axis={rec['axis_corr'].get(1, 0):.2f}")

    dst = os.path.join(repo, "results/pixel/cellIIIP", args.out)
    json.dump(dict(qpos=QPOS, visible=VISIBLE, runs=out), open(dst, "w"), indent=1)
    print("->", dst)


if __name__ == "__main__":
    main()
