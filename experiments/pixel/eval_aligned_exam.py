"""The aligned-exam evaluation for Cell-IIIP. Run ON THE NODE. Zero retraining.

The question this settles (registered in AUDIT before running): is the cheetah
outcome a METHOD failure or an EXAM failure? The named-legs exam graded factors
the scene ranks 6th+; here the SAME frozen checkpoints are regraded on the exam
aligned with the scene's slow structure: {rootz, bthigh, bshin}. rooty stays
excluded by the paper's own Gaussianity checklist (measured kurtosis is
reported here for every DOF so that exclusion is data, not habit).

If the aligned exam clears the conditioned gate, cheetah flips from "cannot
apply to real scenes" to "the exam was misaligned; aligned, the same
representation identifies". If it fails too, the scope framing stands and the
abstract narrows honestly. Either way the verdict is decided by grading, not
by another training run.

Frames must come from the same visual distribution the checkpoints were
trained on, so rollouts apply the IIIP plain-floor edit before rendering.

    CUDA_VISIBLE_DEVICES=4 MUJOCO_EGL_DEVICE_ID=4 python eval_aligned_exam.py
"""
import glob
import json
import math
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
from gen_traj_data import IMG_SIZE, BURN_IN, POLICY_RHO, POLICY_SIG   # noqa: E402
from train_cell import conditioned_alignment                          # noqa: E402
for _c in [os.path.join(HERE, "..", "..", "third_party", "lejepa-id", "experiments")]:
    if os.path.isdir(os.path.join(_c, "lejepa_id")):
        sys.path.insert(0, os.path.abspath(_c))
from lejepa_id.models import make_cnn_encoder                         # noqa: E402

QPOS = ["rootx", "rootz", "rooty",
        "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
ALIGNED = [1, 3, 4]          # rootz, bthigh, bshin: the slow-structure exam
LEGS = [3, 4, 8]             # the original named exam, same frames, for contrast


def rollout(env, rng, steps):
    spec = env.action_spec()
    env.reset()
    # IIIP visual spec: plain floor, same edit as gen_traj_data CELLS["IIIP"].
    try:
        env.physics.named.model.mat_texid['grid'] = -1
    except KeyError:
        for name in env.physics.named.model.mat_texid.axes.row.names:
            if 'grid' in name or 'ground' in name or 'floor' in name:
                env.physics.named.model.mat_texid[name] = -1
    a = np.zeros(spec.shape)
    frames, qp = [], []
    for t in range(BURN_IN + steps):
        a = POLICY_RHO * a + POLICY_SIG * np.sqrt(1 - POLICY_RHO ** 2) \
            * rng.standard_normal(spec.shape)
        env.step(np.clip(a, spec.minimum, spec.maximum))
        if t >= BURN_IN:
            qp.append(env.physics.data.qpos.copy())
            frames.append(env.physics.render(IMG_SIZE, IMG_SIZE, camera_id=0)
                          .transpose(2, 0, 1))
    return np.asarray(frames, np.uint8), np.asarray(qp, np.float32)


def split_by_episode(ep):
    eps = np.unique(ep)
    tr = np.isin(ep, eps[: len(eps) // 2])
    return tr, ~tr


def exam(h, z, ep, dims, n_latent, seed):
    """Grade one checkpoint on one factor set. All splits are by episode."""
    tr, ev = split_by_episode(ep)
    per, single = [], []
    for k in dims:
        reg = LinearRegression().fit(h[tr], z[tr, k])
        per.append(float(reg.score(h[ev], z[ev, k])))
        best = -np.inf
        for j in range(h.shape[1]):
            r = LinearRegression().fit(h[tr, j:j + 1], z[tr, k])
            best = max(best, r.score(h[ev, j:j + 1], z[ev, k]))
        single.append(float(best))
    hs = (h[ev] - h[ev].mean(0)) / (h[ev].std(0) + 1e-8)
    zs = (z[ev][:, dims] - z[ev][:, dims].mean(0)) / (z[ev][:, dims].std(0) + 1e-8)
    C = np.abs(hs.T @ zs) / len(hs)
    rows, cols = linear_sum_assignment(-C)
    mcc = float(C[rows, cols].mean())
    per_in = []
    for k in dims:                                # same-sample probe for the gate
        reg = LinearRegression().fit(h[ev], z[ev, k])
        per_in.append(float(reg.score(h[ev], z[ev, k])))
    gate = conditioned_alignment(per_in, mcc, seed=seed, n_latent=n_latent)
    return dict(probe_per=per, probe=float(np.mean(per)),
                single_per=single, single=float(np.mean(single)),
                mcc=mcc, alignment=gate["alignment"], p=gate["p_sim"])


def main():
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    ckpts = sorted(glob.glob(os.path.join(
        repo, "results/pixel/cellIIIP/cellIIIP_*_sigreg_*_d=8/checkpoint.pt")))
    print(f"{len(ckpts)} IIIP sigreg checkpoints")

    env = suite.load("cheetah", "run")
    F, QP, EP = [], [], []
    for e in range(32):
        f, qp = rollout(env, np.random.default_rng(888_000 + e), 250)
        F.append(f); QP.append(qp); EP.append(np.full(len(f), e))
    F, QP, EP = map(np.concatenate, (F, QP, EP))
    print(f"rendered {len(F)} plain-floor frames")

    kurt = {}
    for i, n in enumerate(QPOS):
        x = QP[:, i]; x = (x - x.mean()) / (x.std() + 1e-9)
        kurt[n] = float((x ** 4).mean() - 3)
    print("excess kurtosis per DOF:",
          {k: round(v, 1) for k, v in kurt.items()})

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
                   lamb=float(run.split("lamb=")[1].split("_")[0]),
                   seed=seed,
                   aligned=exam(h, QP, EP, ALIGNED, ck["d_latent"], seed),
                   legs=exam(h, QP, EP, LEGS, ck["d_latent"], seed))
        out.append(rec)
        a, l = rec["aligned"], rec["legs"]
        print(f"{run}: aligned probe={a['probe']:.3f} single={a['single']:.3f} "
              f"mcc={a['mcc']:.3f} align={a['alignment']:.2f} p={a['p']:.4f} | "
              f"legs probe={l['probe']:.3f}")

    dst = os.path.join(repo, "results/pixel/cellIIIP/aligned_exam.json")
    json.dump(dict(kurtosis=kurt, runs=out), open(dst, "w"), indent=1)
    print("->", dst)


if __name__ == "__main__":
    main()
