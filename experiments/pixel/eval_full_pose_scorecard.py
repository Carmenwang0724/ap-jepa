"""Full-pose scorecard for Cell-IIIP: grade ALL cheetah DOFs on frozen runs.

Why this exists. The named exam graded three leg joints the scene ranks 6th+,
and the aligned exam graded three slow DOFs chosen after the slot audit. Both
are subsets. A reviewer asking "why not just name every visible degree of
freedom?" currently has no answer in the record, and that question is cheap to
answer: the stored embeddings already contain whatever the encoder learned, so
every DOF can be graded without retraining, re-rendering, or a GPU.

This is a SCORECARD, not a certification. No criterion is pre-registered here
and none of these numbers may be reported as a win. Its job is to say which
DOFs the representation holds and which arm holds them on axes, so that the
decision about a full-pose Cell-III' retrain is made on measurement rather
than on the deadlock argument in pixel_cells_report (naming few loses seats,
naming all admits heavy-tailed rooty), which was written before any DOF except
the named triple had been graded on these checkpoints.

Two phases, because dm_control lives on the node and the grading does not:

    # on the node (physics only, no EGL, no GPU, ~1 min)
    python eval_full_pose_scorecard.py qpos --out qpos_IIIP.npz

    # anywhere (pure numpy/sklearn)
    python eval_full_pose_scorecard.py grade --qpos qpos_IIIP.npz \
        --results results/pixel/cellIIIP --out full_pose_scorecard.json

Correctness is not assumed. The replayed qpos is checked column-for-column
against the z_ev/z_tr stored inside each embeddings.npz; the named triple is
{bthigh, bshin, ffoot} = qpos columns [3, 4, 8], so an exact match proves the
replayed frames are the frames the embeddings were computed on. A mismatch
aborts rather than producing plausible numbers on misaligned rows.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

QPOS = ["rootx", "rootz", "rooty",
        "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
NAMED = [3, 4, 8]              # bthigh, bshin, ffoot: what z_ev/z_tr hold
VISIBLE = [1, 2, 3, 4, 5, 6, 7, 8]   # all but rootx, which the tracking camera erases
ALIGNED = [1, 3, 4]            # rootz, bthigh, bshin: the registered aligned exam
N_FIT = 4096                   # train_cell cfg n_fit; z_tr is z_t[:n_fit], not a sample


# ─────────────────────────────────────────────────────────── phase 1: qpos ────
def replay_episode(ep_seed, steps, mode, hop_train, hop_eval_min, plain_floor):
    """gen_traj_data.run_episode with the render calls removed.

    Every line that touches the RNG or the physics is kept in the same order,
    because the action sequence is what makes the replay deterministic. The
    plain-floor edit is a material texture id and cannot move the dynamics, but
    it is applied anyway so this function stays a line-for-line sibling.
    """
    from dm_control import suite
    from gen_traj_data import BURN_IN, POLICY_RHO, POLICY_SIG

    env = suite.load("cheetah", "run", task_kwargs={"random": ep_seed})
    spec = env.action_spec()
    rng = np.random.default_rng(ep_seed)
    a = np.zeros(spec.shape)
    hop = hop_train if mode == "train" else max(hop_train, hop_eval_min)

    env.reset()
    if plain_floor:
        try:
            env.physics.named.model.mat_texid['grid'] = -1
        except KeyError:
            for name in env.physics.named.model.mat_texid.axes.row.names:
                if 'grid' in name or 'ground' in name or 'floor' in name:
                    env.physics.named.model.mat_texid[name] = -1

    qp = []
    for t in range(BURN_IN + steps):
        a = POLICY_RHO * a + POLICY_SIG * np.sqrt(1 - POLICY_RHO ** 2) \
            * rng.standard_normal(spec.shape)
        ts = env.step(np.clip(a, spec.minimum, spec.maximum))
        if t >= BURN_IN and (t - BURN_IN) % hop == 0:
            qp.append(env.physics.data.qpos.copy())
        if ts.last():
            break
    return np.asarray(qp, np.float32)


def build_qpos(args):
    """Reproduce the eval and train factor grids, carrying all 9 DOFs."""
    k = args.delta // args.hop            # pair stride on the hop grid
    ev = [replay_episode(args.base_seed + 100_000 + i, args.steps, "eval",
                         args.hop, 16, args.plain_floor)
          for i in range(args.eval_episodes)]
    qpos_ev = np.concatenate(ev)

    # Train rows are the pair heads, episode by episode, and z_tr is the FIRST
    # n_fit of them, so replay only as many episodes as that prefix needs.
    tr, total = [], 0
    for i in range(args.train_episodes):
        q = replay_episode(args.base_seed + i, args.steps, "train",
                           args.hop, 16, args.plain_floor)
        if len(q) <= k:
            continue
        tr.append(q[:-k])
        total += len(q) - k
        if total >= N_FIT:
            break
    qpos_tr = np.concatenate(tr)[:N_FIT]

    ep_ev = np.concatenate([np.full(len(q), i) for i, q in enumerate(ev)])
    np.savez_compressed(args.out, qpos_ev=qpos_ev, qpos_tr=qpos_tr,
                        ep_ev=ep_ev, names=np.array(QPOS))
    print(f"eval  qpos {qpos_ev.shape}  ({args.eval_episodes} episodes)")
    print(f"train qpos {qpos_tr.shape}  (first {N_FIT} pair heads)")
    print(f"wrote {args.out}")


# ────────────────────────────────────────────────────────── phase 2: grade ────
def grade(args):
    from sklearn.linear_model import LinearRegression
    from scipy.optimize import linear_sum_assignment
    from scipy.stats import kurtosis, wilcoxon
    from train_cell import conditioned_alignment, monitor_acc

    d = np.load(args.qpos, allow_pickle=True)
    qpos_ev, qpos_tr = d["qpos_ev"], d["qpos_tr"]

    runs = []
    for path in sorted(glob.glob(os.path.join(args.results, "*", "embeddings.npz"))):
        name = os.path.basename(os.path.dirname(path))
        m = re.search(r"_(diagonal|identity)_.*lamb=([0-9.e-]+)_seed=(\d+)", name)
        if not m:
            continue
        arm, lamb, seed = m.group(1), float(m.group(2)), int(m.group(3))
        if args.lamb is not None and abs(lamb - args.lamb) > 1e-12:
            continue
        if seed < args.min_seed:
            continue
        e = np.load(path)
        h_tr, h_ev, z_ev, z_tr = e["h_tr"], e["h_ev"], e["z_ev"], e["z_tr"]

        # Provenance check: the replayed grid must BE the embedded grid.
        for tag, got, want in (("z_ev", qpos_ev[:len(z_ev), NAMED], z_ev),
                               ("z_tr", qpos_tr[:len(z_tr), NAMED], z_tr)):
            if got.shape != want.shape or not np.allclose(got, want, atol=1e-5):
                raise SystemExit(
                    f"{name}: replayed qpos does not match stored {tag} "
                    f"(shapes {got.shape} vs {want.shape}, "
                    f"max|diff| {np.abs(got[:len(want)] - want).max() if got.size else float('nan'):.3e}). "
                    "Physics replay is not reproducing the embedded frames; "
                    "refusing to grade misaligned rows.")

        y_tr, y_ev = qpos_tr[:len(h_tr)], qpos_ev[:len(h_ev)]
        probe, single, best_j = [], [], []
        for c in range(len(QPOS)):
            probe.append(float(LinearRegression().fit(h_tr, y_tr[:, c])
                               .score(h_ev, y_ev[:, c])))
            sc = [LinearRegression().fit(h_tr[:, j:j + 1], y_tr[:, c])
                  .score(h_ev[:, j:j + 1], y_ev[:, c]) for j in range(h_tr.shape[1])]
            single.append(float(max(sc)))
            best_j.append(int(np.argmax(sc)))

        row = dict(run=name, arm=arm, lamb=lamb, seed=seed, d_latent=h_ev.shape[1],
                   probe={QPOS[c]: probe[c] for c in range(len(QPOS))},
                   single={QPOS[c]: single[c] for c in range(len(QPOS))},
                   best_coord={QPOS[c]: best_j[c] for c in range(len(QPOS))})

        # Exams: the gate needs its MCC and its probe on the SAME sample, per
        # conditioned_alignment's docstring, so both are measured on eval.
        for tag, cols in (("visible", VISIBLE), ("aligned", ALIGNED),
                          ("named", NAMED)):
            zc = y_ev[:, cols]
            hs = (h_ev - h_ev.mean(0)) / (h_ev.std(0) + 1e-8)
            zs = (zc - zc.mean(0)) / (zc.std(0) + 1e-8)
            C = np.abs(hs.T @ zs) / len(h_ev)
            r, c_ = linear_sum_assignment(-C)
            mcc = float(C[r, c_].mean())
            probe_same = [float(LinearRegression().fit(h_ev, zc[:, i])
                                .score(h_ev, zc[:, i])) for i in range(len(cols))]
            gate = conditioned_alignment(probe_same, mcc, n_sim=args.n_sim,
                                         n_latent=h_ev.shape[1])
            row[tag] = dict(
                mcc=mcc, gate_p=gate["p_sim"], alignment=gate["alignment"],
                null_mean=gate["null_mean"], ceiling=gate["ceiling"],
                probe=float(np.mean([probe[c] for c in cols])),
                single=float(np.mean([single[c] for c in cols])),
                monitor=float(np.mean(monitor_acc(h_ev, zc,
                                                  [best_j[c] for c in cols]))))
        runs.append(row)
        print(f"  {name:52s} visible probe {row['visible']['probe']:.3f} "
              f"single {row['visible']['single']:.3f} gate p={row['visible']['gate_p']:.3f}")

    if not runs:
        raise SystemExit(f"no runs matched under {args.results}")

    kurt = {QPOS[c]: float(kurtosis(qpos_ev[:, c])) for c in range(len(QPOS))}
    out = dict(kurtosis_eval_grid=kurt, n_eval=int(len(qpos_ev)), runs=runs,
               note="scorecard only; no pre-registered criterion, not a certification")

    # Paired diagonal-vs-identity across the seeds both arms share.
    paired = {}
    D = {r["seed"]: r for r in runs if r["arm"] == "diagonal"}
    I = {r["seed"]: r for r in runs if r["arm"] == "identity"}
    seeds = sorted(set(D) & set(I))
    if len(seeds) >= 3:
        for tag in ("visible", "aligned", "named"):
            for metric in ("probe", "single", "mcc", "monitor"):
                a = np.array([D[s][tag][metric] for s in seeds])
                b = np.array([I[s][tag][metric] for s in seeds])
                diff = a - b
                se = diff.std(ddof=1) / np.sqrt(len(seeds))
                paired[f"{tag}.{metric}"] = dict(
                    diag=float(a.mean()), iden=float(b.mean()),
                    diff=float(diff.mean()), diff_sd=float(diff.std(ddof=1)),
                    diff_se=float(se), wins=int((a > b).sum()), n=len(seeds),
                    p=float(wilcoxon(a, b).pvalue) if np.any(diff) else 1.0)
            gd = sum(D[s][tag]["gate_p"] < 0.05 for s in seeds)
            gi = sum(I[s][tag]["gate_p"] < 0.05 for s in seeds)
            paired[f"{tag}.gate_rejects"] = dict(diag=gd, iden=gi, n=len(seeds))
        out["paired"] = paired
        out["paired_seeds"] = seeds

    json.dump(out, open(args.out, "w"), indent=1)
    report(out)
    print(f"\nwrote {args.out}")


def report(out):
    runs = out["runs"]
    print("\n=== per-DOF scorecard, mean over seeds ===")
    print(f"{'DOF':10s} {'ex.kurt':>8s} | {'diag probe':>10s} {'diag single':>11s} "
          f"| {'id probe':>9s} {'id single':>9s}")
    print("-" * 68)
    for c, nm in enumerate(QPOS):
        cell = []
        for arm in ("diagonal", "identity"):
            rs = [r for r in runs if r["arm"] == arm]
            cell += [np.mean([r["probe"][nm] for r in rs]) if rs else float("nan"),
                     np.mean([r["single"][nm] for r in rs]) if rs else float("nan")]
        flag = "  <- camera-erased control" if c == 0 else ""
        print(f"{nm:10s} {out['kurtosis_eval_grid'][nm]:8.2f} | {cell[0]:10.3f} "
              f"{cell[1]:11.3f} | {cell[2]:9.3f} {cell[3]:9.3f}{flag}")

    if "paired" not in out:
        return
    print(f"\n=== paired diagonal vs identity, n={len(out['paired_seeds'])} seeds ===")
    for key, v in out["paired"].items():
        if key.endswith("gate_rejects"):
            print(f"{key:26s} diag {v['diag']}/{v['n']}   identity {v['iden']}/{v['n']}")
        else:
            print(f"{key:26s} {v['diag']:.3f} vs {v['iden']:.3f}  "
                  f"diff {v['diff']:+.3f} (SE {v['diff_se']:.3f})  "
                  f"{v['wins']}/{v['n']}  p={v['p']:.4f}")
    print("\nSE is the standard error of the mean difference; the per-run SD is "
          "larger and is what makes single runs overlap.")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("qpos", help="replay physics, dump all-DOF factor grids")
    q.add_argument("--out", default="qpos_IIIP.npz")
    q.add_argument("--base-seed", type=int, default=7000)
    q.add_argument("--steps", type=int, default=1000)
    q.add_argument("--eval-episodes", type=int, default=32)
    q.add_argument("--train-episodes", type=int, default=850)
    q.add_argument("--hop", type=int, default=11)
    q.add_argument("--delta", type=int, default=11)
    q.add_argument("--plain-floor", action="store_true", default=True)
    q.add_argument("--textured-floor", dest="plain_floor", action="store_false")
    q.set_defaults(func=build_qpos)

    g = sub.add_parser("grade", help="score every DOF on the stored embeddings")
    g.add_argument("--qpos", default="qpos_IIIP.npz")
    g.add_argument("--results", default="results/pixel/cellIIIP")
    g.add_argument("--out", default="full_pose_scorecard.json")
    g.add_argument("--lamb", type=float, default=0.5)
    g.add_argument("--min-seed", type=int, default=5,
                   help="5 keeps the certification seeds and drops the scouts")
    g.add_argument("--n-sim", type=int, default=4000)
    g.set_defaults(func=grade)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
