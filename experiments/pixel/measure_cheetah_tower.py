"""Measure the cheetah competitor tower at the spec stride. CPU only, no GPU,
no rendering: this is pure physics plus numpy.

Settles the question the full-pose table raised. Once every visible DOF is
both a latent slot and an exam question, type-2 squatting is gone by
construction, so whatever still blocks certification must be one of:
  (a) the DOFs are not spectrally separated (near-degenerate rho), in which
      case the THEOREM ITSELF does not claim identifiability inside the
      degenerate block, and no amount of naming helps;
  (b) second-order terms (squares and pairwise products) outrank the DOFs, so
      the competitor set is not closed under naming, which is the tower/basket
      threat rather than the neighbour threat;
  (c) individual factors are heavy-tailed (the genuine Gaussianity issue),
      reported here with SIGN, since -1.5 (bounded, platykurtic) and +76
      (rare-event heavy tail) are opposite risks.

    python measure_cheetah_tower.py --delta 11
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_traj_data import BURN_IN, POLICY_RHO, POLICY_SIG      # noqa: E402

QPOS = ["rootx", "rootz", "rooty",
        "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
VISIBLE = [1, 2, 3, 4, 5, 6, 7, 8]        # rootx is erased by the camera


def rollout_states(env, rng, steps):
    spec = env.action_spec()
    env.reset()
    a = np.zeros(spec.shape)
    qp = []
    for t in range(BURN_IN + steps):
        a = POLICY_RHO * a + POLICY_SIG * np.sqrt(1 - POLICY_RHO ** 2) \
            * rng.standard_normal(spec.shape)
        env.step(np.clip(a, spec.minimum, spec.maximum))
        if t >= BURN_IN:
            qp.append(env.physics.data.qpos.copy())
    return np.asarray(qp, np.float32)


def rho_at(series, ep, delta):
    """Autocorrelation at lag delta, pooled within episodes."""
    num, den = [], []
    for e in np.unique(ep):
        x = series[ep == e]
        if len(x) <= delta:
            continue
        x = x - x.mean()
        num.append((x[:-delta] * x[delta:]).sum())
        den.append((x * x).sum())
    return float(np.sum(num) / (np.sum(den) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=int, default=11)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--steps", type=int, default=1000)
    args = ap.parse_args()

    from dm_control import suite
    env = suite.load("cheetah", "run")
    QP, EP = [], []
    for e in range(args.episodes):
        qp = rollout_states(env, np.random.default_rng(31_000 + e), args.steps)
        QP.append(qp); EP.append(np.full(len(qp), e))
    QP, EP = np.concatenate(QP), np.concatenate(EP)
    print(f"{len(QP)} states from {args.episodes} episodes, delta={args.delta}")

    # standardized DOFs; kurtosis carries its SIGN on purpose
    Z, kurt = {}, {}
    for i in VISIBLE:
        x = QP[:, i]
        z = (x - x.mean()) / (x.std() + 1e-9)
        Z[QPOS[i]] = z
        kurt[QPOS[i]] = float((z ** 4).mean() - 3)

    tower = {}
    for n, z in Z.items():
        tower[n] = rho_at(z, EP, args.delta)
    for n, z in Z.items():                       # He2: squares
        s = z ** 2 - 1
        tower[f"He2({n})"] = rho_at((s - s.mean()) / (s.std() + 1e-9), EP, args.delta)
    for a, b in itertools.combinations(Z, 2):    # He11: pairwise products
        s = Z[a] * Z[b]
        tower[f"{a}*{b}"] = rho_at((s - s.mean()) / (s.std() + 1e-9), EP, args.delta)

    ranked = sorted(tower.items(), key=lambda kv: -kv[1])
    print(f"\n{len(tower)} competitors total ({len(VISIBLE)} DOFs + "
          f"{len(VISIBLE)} squares + {len(VISIBLE)*(len(VISIBLE)-1)//2} products)")
    print("\n=== top 16 of the whole tower ===")
    for i, (n, r) in enumerate(ranked[:16], 1):
        tag = "  <- DOF" if n in Z else ""
        print(f"{i:>3}. {n:<24} rho={r:+.4f}{tag}")

    print("\n=== the 8 visible DOFs alone, with adjacent gaps ===")
    dofs = sorted(((n, tower[n]) for n in Z), key=lambda kv: -kv[1])
    for i, (n, r) in enumerate(dofs):
        gap = "" if i == 0 else f"  gap={dofs[i-1][1] - r:+.4f}"
        print(f"  {i+1}. {n:<10} rho={r:+.4f}  kurt={kurt[n]:+.2f}{gap}")
    gaps = [dofs[i-1][1] - dofs[i][1] for i in range(1, len(dofs))]
    print(f"  min adjacent gap = {min(gaps):.4f}   "
          f"(the theorem's spectral gap G is driven by this)")

    n_above = sum(1 for n, r in ranked if n not in Z and r > dofs[-1][1])
    print(f"\n=== the naming question ===")
    print(f"  non-DOF competitors ranking above the SLOWEST DOF: {n_above}")
    print(f"  non-DOF competitors ranking above the FASTEST DOF: "
          f"{sum(1 for n, r in ranked if n not in Z and r > dofs[0][1])}")
    print(f"  top non-DOF competitor: {[ (n,round(r,4)) for n,r in ranked if n not in Z ][0]}")

    dst = os.path.join(HERE, "..", "..", "results", "paper",
                       f"cheetah_tower_delta{args.delta}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(dict(delta=args.delta, kurtosis=kurt, tower=tower,
                   dof_order=[n for n, _ in dofs]), open(dst, "w"), indent=1)
    print("\n->", os.path.abspath(dst))


if __name__ == "__main__":
    main()
