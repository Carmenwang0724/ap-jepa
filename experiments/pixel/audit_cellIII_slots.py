"""Name every slot's occupier in the d=8 Cell-III runs. Run ON THE NODE.

verify_cellIII_nuisance.py priced rootz (0.597 vs named mean 0.169) but only
against qpos. The d=8 sweep then showed ALL EIGHT slots running w = 0.85-0.99 at
lambda <= 1e-1, and at 5e-1 two slots carrying w ~ 0.93-0.95 with ZERO leg
correlation. Those two unnamed winners are the fork variable for Cell-III's
future:

  (a) episode-constant context (per-episode gait attractor, mean speed):
      fixable at the DATA level (mixing / reset design), same legitimacy class
      as pinning the reacher target, because it restores the stationarity the
      OU condition already assumes.
  (b) real slow visible physics (rootz, pitch, gait envelope): the corrected
      protocol applies, and the factor set must be re-specified from the
      scene's full slowness ranking (rootz joins, ffoot priced out ex ante).
  (c) neither dominates and the slow mass is unexplained: no honest positive
      cell here; Cell-I carries the second win.

Method notes, each load-bearing:
  - Split is BY EPISODE everywhere. An episode-constant candidate leaks through
    any within-episode split and would fake a high frame-level R2.
  - Velocities are included as a CONTROL. A single-frame encoder cannot see
    velocity (the frame is velocity-independent), so any qvel R2 must route
    through visible pose correlates; if the gait ENVELOPE (smoothed speed)
    probes high while instantaneous qvel does not, the slot holds a slow
    visible gait posture, not "speed".
  - The tracking camera erases rootx but not rootx MOD the floor tile: the
    ground texture scrolls, so the visible quantity is a wrapped phase. Probed
    as [cos, sin](2 pi rootx / L) with L scanned; raw rootx stays as the
    expected-negative control.
  - ICC per slot = between-episode variance share of h_j. High ICC says
    "episode-constant content" without naming it first; the episode-level
    covariates then try to name it.

    python audit_cellIII_slots.py            # default: 5e-1 both arms + 1e-1 diag
    python audit_cellIII_slots.py --patterns 'results/pixel/cellIII/*lamb=0.5*_d=8'
"""
import argparse
import glob
import json
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "glfw")
else:
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from dm_control import suite
from sklearn.linear_model import LinearRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_traj_data import IMG_SIZE, BURN_IN, POLICY_RHO, POLICY_SIG   # noqa: E402
for _c in [os.path.join(HERE, "..", "..", "third_party", "lejepa-id", "experiments"),
           os.path.join(HERE, "..", "..", "lejepa-id", "upstream", "experiments")]:
    if os.path.isdir(os.path.join(_c, "lejepa_id")):
        sys.path.insert(0, os.path.abspath(_c))
        break
from lejepa_id.models import make_cnn_encoder                         # noqa: E402

QPOS = ["rootx", "rootz", "rooty",
        "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
NAMED = {"bthigh", "bshin", "ffoot"}
PHASE_SCAN = [0.25, 0.5, 1.0, 2.0, 4.0]
GAIT_WIN = 41


def rollout(env, rng, steps):
    spec = env.action_spec()
    env.reset()
    a = np.zeros(spec.shape)
    frames, qp, qv = [], [], []
    for t in range(BURN_IN + steps):
        a = POLICY_RHO * a + POLICY_SIG * np.sqrt(1 - POLICY_RHO ** 2) \
            * rng.standard_normal(spec.shape)
        a = np.clip(a, spec.minimum, spec.maximum)
        env.step(a)
        if t >= BURN_IN:
            qp.append(env.physics.data.qpos.copy())
            qv.append(env.physics.data.qvel.copy())
            frames.append(env.physics.render(IMG_SIZE, IMG_SIZE, camera_id=0)
                          .transpose(2, 0, 1))
    return (np.asarray(frames, np.uint8),
            np.asarray(qp, np.float32), np.asarray(qv, np.float32))


def smooth_within(x, ep, win):
    out = np.empty_like(x)
    k = np.ones(win) / win
    for e in np.unique(ep):
        m = ep == e
        out[m] = np.convolve(np.pad(x[m], win // 2, mode="edge"), k, "valid")
    return out


def build_candidates(qp, qv, ep):
    """name -> (series, kind). Kinds: frame | control | episode."""
    C = {}
    for i, n in enumerate(QPOS):
        C[n] = (qp[:, i], "control" if n == "rootx" else "frame")
    for i, n in enumerate(QPOS):
        C[f"vel_{n}"] = (qv[:, i], "control")
    speed = np.abs(qv[:, 0])
    C["speed_inst"] = (speed, "control")
    C["gait_envelope"] = (smooth_within(speed, ep, GAIT_WIN), "frame")
    for stat, arr in [("mean_speed", speed), ("mean_rootz", qp[:, 1]),
                      ("mean_rooty", qp[:, 2])]:
        per = np.zeros(len(ep), np.float32)
        for e in np.unique(ep):
            per[ep == e] = arr[ep == e].mean()
        C[f"ep_{stat}"] = (per, "episode")
    return C


def probe_ep_split(h, y, ep, cols=None):
    """R2 with an episode split; y may be 1 or 2 columns."""
    eps = np.unique(ep)
    tr = np.isin(ep, eps[: len(eps) // 2])
    y = y if y.ndim == 2 else y[:, None]
    if cols is not None:
        h = h[:, cols]
    if y[tr].std(0).min() < 1e-9:
        return float("nan")
    return float(LinearRegression().fit(h[tr], y[tr]).score(h[~tr], y[~tr]))


def phase_probe(h, rootx, ep):
    best = (-np.inf, None)
    for L in PHASE_SCAN:
        ang = 2 * np.pi * rootx / L
        r2 = probe_ep_split(h, np.stack([np.cos(ang), np.sin(ang)], 1), ep)
        if r2 > best[0]:
            best = (r2, L)
    return best


def icc(hj, ep):
    mu = hj.mean()
    between = np.mean([(hj[ep == e].mean() - mu) ** 2 for e in np.unique(ep)])
    total = hj.var() + 1e-12
    return float(between / total)


def classify(rows, phase_r2):
    """Slot verdict from its best correlate."""
    name, r = rows[0]
    if r < 0.25:
        return "UNEXPLAINED"
    if name.startswith("ep_"):
        return "EPISODE-CONSTANT (a)"
    if name == "rootx_phase":
        return "BACKGROUND-PHASE (a)"
    if name in ("rootz", "rooty") or name == "gait_envelope":
        return "SLOW PHYSICS (b)"
    if name in NAMED or name in ("bfoot", "fthigh", "fshin"):
        return "joint content"
    return "velocity-correlate (check)"


def main():
    ap = argparse.ArgumentParser()
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    ap.add_argument("--patterns", default=(
        "results/pixel/cellIII/cellIII_*_sigreg_lamb=0.5_seed=*_d=8,"
        "results/pixel/cellIII/cellIII_diagonal_sigreg_lamb=0.1_seed=*_d=8"))
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--plain-floor", action="store_true",
                    help="roll audit episodes with the ground texture detached, "
                         "matching IIIP training data; without it an IIIP "
                         "checkpoint is probed out of domain")
    ap.add_argument("--steps", type=int, default=250)
    args = ap.parse_args()

    ckpts = sorted(sum((glob.glob(os.path.join(repo, p.strip(), "checkpoint.pt"))
                        for p in args.patterns.split(",")), []))
    if not ckpts:
        raise SystemExit(f"no checkpoints match {args.patterns}")
    print(f"{len(ckpts)} checkpoints, {args.episodes} fresh episodes x {args.steps} steps")

    env = suite.load("cheetah", "run")
    if args.plain_floor:
        try:
            env.physics.named.model.mat_texid['grid'] = -1
        except KeyError:
            for name in env.physics.named.model.mat_texid.axes.row.names:
                if 'grid' in name or 'ground' in name or 'floor' in name:
                    env.physics.named.model.mat_texid[name] = -1
    F, QP, QV, EP = [], [], [], []
    for e in range(args.episodes):
        f, qp, qv = rollout(env, np.random.default_rng(777_000 + e), args.steps)
        F.append(f); QP.append(qp); QV.append(qv)
        EP.append(np.full(len(f), e))
    F, QP, QV, EP = map(np.concatenate, (F, QP, QV, EP))
    print(f"rendered {len(F)} frames")
    cands = build_candidates(QP, QV, EP)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tally = {}
    for ck_path in ckpts:
        run_dir = os.path.dirname(ck_path)
        run = os.path.basename(run_dir)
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
        try:
            w = json.load(open(os.path.join(run_dir, "result.json"))).get("w_final")
        except FileNotFoundError:
            w = None

        hs = (h - h.mean(0)) / (h.std(0) + 1e-8)
        print(f"\n================ {run}")
        print("full-h probes (episode split):")
        for name, (series, kind) in cands.items():
            r2 = probe_ep_split(h, series.astype(np.float64), EP)
            mark = "NAMED" if name in NAMED else kind
            if not np.isnan(r2) and (r2 > 0.15 or name in NAMED):
                print(f"   {name:<16} {r2:6.3f}  [{mark}]")
        pr2, pL = phase_probe(h, QP[:, 0], EP)
        print(f"   rootx_phase      {pr2:6.3f}  [frame]  (best tile L={pL})")

        print(f"{'slot':<5}{'w':>6}{'ICC':>6}   top correlates                     verdict")
        for j in range(h.shape[1]):
            rows = []
            for name, (series, kind) in cands.items():
                s = (series - series.mean()) / (series.std() + 1e-8)
                rows.append((name, float(np.abs(hs[:, j] @ s) / len(s))))
            ang = 2 * np.pi * QP[:, 0] / pL
            for nm, sr in [("rootx_phase",
                            np.abs(np.cos(ang) * hs[:, j]).mean() * 0 +
                            max(abs(np.corrcoef(hs[:, j], np.cos(ang))[0, 1]),
                                abs(np.corrcoef(hs[:, j], np.sin(ang))[0, 1])))]:
                rows.append((nm, float(sr)))
            rows.sort(key=lambda t: -t[1])
            verdict = classify(rows, pr2)
            tally[verdict] = tally.get(verdict, 0) + 1
            wj = f"{w[j]:.2f}" if w else "  - "
            top = "  ".join(f"{n}:{r:.2f}" for n, r in rows[:3])
            print(f"{j:<5}{wj:>6}{icc(hs[:, j], EP):>6.2f}   {top:<37} {verdict}")

    print("\n================ AGGREGATE SLOT VERDICTS")
    for v, n in sorted(tally.items(), key=lambda t: -t[1]):
        print(f"   {v:<24} {n}")
    print("\nFork reading: (a)-classes fixable at the data level; (b)-classes go to")
    print("the corrected protocol (respec from the full slowness ranking); a large")
    print("UNEXPLAINED share means (c), and Cell-I carries the second win.")


if __name__ == "__main__":
    main()
