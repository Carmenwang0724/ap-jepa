"""Quantify how reproducible the cheetah numbers are. Two phases.

Phase 1 (CPU, no rendering): the tower with uncertainty. Episode bootstrap for
every rho and every adjacent gap, repeated across independent rollout batches,
plus bootstrap CIs on kurtosis. Settles whether the 0.0013 gap and rooty's rho
are estimates one may quote as facts.

Phase 2 (GPU): regrade the full-pose exam on SEVERAL independent rollout
batches, so per-factor probe/single figures carry a batch-to-batch spread
rather than a single number. Also grades every factor on the WHITENING
checkpoints, which tests the rooty mechanism directly: if rooty is suppressed
by SIGReg's distribution matching, it should fare better under whitening,
which only constrains second moments.

    CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python verify_cheetah_stability.py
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
from gen_traj_data import BURN_IN, POLICY_RHO, POLICY_SIG      # noqa: E402
from eval_aligned_exam import rollout, split_by_episode, QPOS  # noqa: E402
for _c in [os.path.join(HERE, "..", "..", "third_party", "lejepa-id", "experiments")]:
    if os.path.isdir(os.path.join(_c, "lejepa_id")):
        sys.path.insert(0, os.path.abspath(_c))
from lejepa_id.models import make_cnn_encoder                  # noqa: E402

VISIBLE = [1, 2, 3, 4, 5, 6, 7, 8]
DELTA = 11
BOOT = 1000


def rho_from(series, ep, eps_used, delta=DELTA):
    num = den = 0.0
    for e in eps_used:
        x = series[ep == e]
        if len(x) <= delta:
            continue
        x = x - x.mean()
        num += float((x[:-delta] * x[delta:]).sum())
        den += float((x * x).sum())
    return num / (den + 1e-12)


def phase1():
    print("=" * 70)
    print("PHASE 1: tower with uncertainty (CPU)")
    env = suite.load("cheetah", "run")
    for base in (31_000, 51_000, 71_000):
        QP, EP = [], []
        for e in range(40):
            spec = env.action_spec(); env.reset()
            a = np.zeros(spec.shape); rng = np.random.default_rng(base + e); qp = []
            for t in range(BURN_IN + 1000):
                a = POLICY_RHO * a + POLICY_SIG * np.sqrt(1 - POLICY_RHO ** 2) \
                    * rng.standard_normal(spec.shape)
                env.step(np.clip(a, spec.minimum, spec.maximum))
                if t >= BURN_IN:
                    qp.append(env.physics.data.qpos.copy())
            QP.append(np.asarray(qp, np.float32)); EP.append(np.full(len(qp), e))
        QP, EP = np.concatenate(QP), np.concatenate(EP)
        eps = np.unique(EP)

        Z = {QPOS[i]: (QP[:, i] - QP[:, i].mean()) / (QP[:, i].std() + 1e-9)
             for i in VISIBLE}
        point = {n: rho_from(z, EP, eps) for n, z in Z.items()}
        kurt = {n: float((z ** 4).mean() - 3) for n, z in Z.items()}

        rng = np.random.default_rng(7)
        boots = {n: [] for n in Z}
        kboot = {n: [] for n in Z}
        for _ in range(BOOT):
            draw = rng.choice(eps, size=len(eps), replace=True)
            for n, z in Z.items():
                boots[n].append(rho_from(z, EP, draw))
                m = np.isin(EP, draw)
                zz = (z[m] - z[m].mean()) / (z[m].std() + 1e-9)
                kboot[n].append(float((zz ** 4).mean() - 3))

        print(f"\n--- rollout base seed {base} ---")
        order = sorted(point, key=lambda n: -point[n])
        for n in order:
            b = np.array(boots[n]); k = np.array(kboot[n])
            print(f"  {n:<8} rho={point[n]:+.4f}  CI[{np.percentile(b,2.5):+.4f},"
                  f"{np.percentile(b,97.5):+.4f}]   kurt={kurt[n]:+.2f}"
                  f"  CI[{np.percentile(k,2.5):+.2f},{np.percentile(k,97.5):+.2f}]")
        print("  adjacent gaps:")
        for i in range(len(order) - 1):
            a_, b_ = order[i], order[i + 1]
            gb = np.array(boots[a_]) - np.array(boots[b_])
            lo, hi = np.percentile(gb, [2.5, 97.5])
            flag = "  <- CI CROSSES ZERO" if lo < 0 < hi else ""
            print(f"    {a_:<8}-{b_:<8} gap={point[a_]-point[b_]:+.4f}"
                  f"  CI[{lo:+.4f},{hi:+.4f}]{flag}")


def grade_all(h, z, ep):
    tr, ev = split_by_episode(ep)
    out = {}
    for k in VISIBLE + [0]:
        reg = LinearRegression().fit(h[tr], z[tr, k])
        probe = float(reg.score(h[ev], z[ev, k]))
        best = -np.inf
        for j in range(h.shape[1]):
            r = LinearRegression().fit(h[tr, j:j + 1], z[tr, k])
            best = max(best, r.score(h[ev, j:j + 1], z[ev, k]))
        out[QPOS[k]] = (probe, float(best))
    return out


def phase2():
    print("\n" + "=" * 70)
    print("PHASE 2: full-pose across independent rollout batches (GPU)")
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    ck_sig = sorted(glob.glob(os.path.join(
        repo, "results/pixel/cellIIIP/cellIIIP_*_sigreg_lamb=0.5_seed=*_d=8/checkpoint.pt")))
    ck_wh = sorted(glob.glob(os.path.join(
        repo, "results/pixel/cellIIIP/cellIIIP_*_whitening_*/checkpoint.pt")))
    ck_sig = [c for c in ck_sig if 5 <= int(c.split("seed=")[1].split("_")[0]) <= 14]
    print(f"{len(ck_sig)} sigreg cert checkpoints, {len(ck_wh)} whitening checkpoints")

    env = suite.load("cheetah", "run")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for base in (999_000, 444_000, 222_000):
        F, QP, EP = [], [], []
        for e in range(32):
            f, qp = rollout(env, np.random.default_rng(base + e), 250)
            F.append(f); QP.append(qp); EP.append(np.full(len(f), e))
        F, QP, EP = map(np.concatenate, (F, QP, EP))
        for ck_path in ck_sig + ck_wh:
            run = os.path.basename(os.path.dirname(ck_path))
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            enc = make_cnn_encoder(d_latent=ck["d_latent"], device=device)
            enc.load_state_dict(ck["encoder_state_dict"]); enc.eval()
            mean = np.asarray(ck["mean"], np.float32)
            std = np.asarray(ck["std"], np.float32) + 1e-6
            x = (F.astype(np.float32) / 255.0 - mean[None, :, None, None]) / std[None, :, None, None]
            with torch.no_grad():
                h = torch.cat([enc(torch.from_numpy(x[i:i + 256]).to(device)).cpu()
                               for i in range(0, len(x), 256)]).numpy()
            results.setdefault(run, {})[base] = grade_all(h, QP, EP)
        print(f"  batch {base} graded")

    dst = os.path.join(repo, "results/pixel/cellIIIP/stability.json")
    json.dump(results, open(dst, "w"), indent=1)

    print("\n--- per-factor probe across 3 rollout batches (sigreg diagonal, mean over seeds) ---")
    for arm, sel in [("sigreg diagonal", lambda r: "diagonal" in r and "sigreg" in r),
                     ("sigreg identity", lambda r: "identity" in r and "sigreg" in r),
                     ("whitening diagonal", lambda r: "diagonal" in r and "whitening" in r),
                     ("whitening identity", lambda r: "identity" in r and "whitening" in r)]:
        runs = [r for r in results if sel(r)]
        if not runs:
            continue
        print(f"  [{arm}]  n={len(runs)}")
        for f in ["rooty", "rootz", "bthigh", "fshin", "ffoot", "rootx"]:
            vals = [np.mean([results[r][b][f][0] for r in runs]) for b in (999_000, 444_000, 222_000)]
            print(f"    {f:<8} probe per batch: " +
                  "  ".join(f"{v:+.3f}" for v in vals) +
                  f"   spread {max(vals)-min(vals):.3f}")
    print("->", dst)


if __name__ == "__main__":
    phase1()
    phase2()
