"""Threshold-monitor downstream task on cheetah, plus concentration by d.

This closes the gap flagged 2026-08-24: the monitor task ran on the synthetic
cells and Cell-II but never on Cell-III, although it is the direct
operationalization of the paper's readout/control motivation. The alarm is
written on ONE coordinate, which is exactly what a rotated representation
cannot support.

Task, matching the existing monitor protocol: for each factor, the alarm is
"factor below its median". The rule is a threshold on the single best
coordinate, chosen and calibrated on the fit episodes and scored on held-out
episodes. We report BALANCED accuracy, so 0.5 is chance regardless of class
skew. Predictions D1-D4 were registered in advance.

    CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python eval_monitor.py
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
GROUPS = [("results/pixel/cellIIIP/cellIIIP_*_sigreg_lamb=0.1_*_d=32", 5, 24, "d32_l0.1"),
          ("results/pixel/cellIIIP/cellIIIP_*_sigreg_lamb=0.1_*_d=16", 0, 4, "d16_l0.1"),
          ("results/pixel/cellIIIP/cellIIIP_*_sigreg_lamb=0.5_*_d=8", 5, 14, "d8_l0.5")]


def balanced_acc(pred, truth):
    pos, neg = truth, ~truth
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    return float(0.5 * ((pred & pos).sum() / pos.sum() + (~pred & neg).sum() / neg.sum()))


def monitor_one(h, y, tr, ev):
    """Best single coordinate + threshold, both chosen on the fit split."""
    thr_y = np.median(y[tr])
    alarm_tr, alarm_ev = y[tr] < thr_y, y[ev] < thr_y
    best = (-np.inf, None)
    for j in range(h.shape[1]):
        col_tr, col_ev = h[tr, j], h[ev, j]
        # candidate thresholds: quantiles of the fit-split coordinate
        for q in np.linspace(5, 95, 19):
            t = np.percentile(col_tr, q)
            for sign in (1, -1):
                acc = balanced_acc((col_tr * sign) < (t * sign), alarm_tr)
                if acc > best[0]:
                    best = (acc, (j, t, sign))
    j, t, sign = best[1]
    return balanced_acc((h[ev, j] * sign) < (t * sign), alarm_ev)


def single_r2(h, y, tr, ev):
    best = -np.inf
    for j in range(h.shape[1]):
        r = LinearRegression().fit(h[tr, j:j + 1], y[tr])
        best = max(best, r.score(h[ev, j:j + 1], y[ev]))
    return float(best)


def main():
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    env = suite.load("cheetah", "run", task_kwargs={"random": 424242})
    F, QP, EP = [], [], []
    for e in range(32):
        f, qp = rollout(env, np.random.default_rng(999_000 + e), 250)
        F.append(f); QP.append(qp); EP.append(np.full(len(f), e))
    F, QP, EP = map(np.concatenate, (F, QP, EP))
    tr, ev = split_by_episode(EP)
    print(f"{len(F)} frames, fit {len(tr)} / eval {len(ev)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for pattern, lo, hi, tag in GROUPS:
        ckpts = sorted(glob.glob(os.path.join(repo, pattern, "checkpoint.pt")))
        ckpts = [c for c in ckpts if lo <= int(c.split("seed=")[1].split("_")[0]) <= hi]
        print(f"\n[{tag}] {len(ckpts)} checkpoints")
        for ck_path in ckpts:
            run = os.path.basename(os.path.dirname(ck_path))
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            enc = make_cnn_encoder(d_latent=ck["d_latent"], device=device)
            enc.load_state_dict(ck["encoder_state_dict"]); enc.eval()
            mean = np.asarray(ck["mean"], np.float32)
            std = np.asarray(ck["std"], np.float32) + 1e-6
            x = (F.astype(np.float32) / 255.0 - mean[None, :, None, None]) / std[None, :, None, None]
            with torch.no_grad():
                h = torch.cat([enc(torch.from_numpy(x[i:i + 256]).to(device)).cpu()
                               for i in range(0, len(x), 256)]).numpy().astype(np.float64)
            mon, sing, prob = {}, {}, {}
            for k in VISIBLE:
                mon[k] = monitor_one(h, QP[:, k], tr, ev)
                sing[k] = single_r2(h, QP[:, k], tr, ev)
                prob[k] = float(LinearRegression().fit(h[tr], QP[tr, k]).score(h[ev], QP[ev, k]))
            out.append(dict(group=tag, run=run,
                            seed=int(run.split("seed=")[1].split("_")[0]),
                            pred=("diagonal" if "diagonal" in run else "identity"),
                            monitor=mon, single=sing, probe=prob))
            print(f"  {run}: monitor rootz {mon[1]:.3f} rooty {mon[2]:.3f}")

    dst = os.path.join(repo, "results/pixel/cellIIIP/monitor_task.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("->", dst)


if __name__ == "__main__":
    main()
