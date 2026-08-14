"""Does any stride put the named legs near the top of the slowness ranking?

Fork-1 option A: the cheapest possible answer, CPU only, no rendering, no
training. Roll the pinned-policy episodes ONCE, then evaluate the whole
competitor tower at many lags from the same data, since autocorrelation at
every lag comes from the same trajectories.

Why this could work: slowness ranking is a property of environment x policy x
delta, and delta is the one lever never varied. The legs are gait-driven and
roughly periodic, so their autocorrelation need not decay monotonically in
delta the way a random-walk-like body coordinate does. If some stride lifts
the legs above rootz and rooty, Cell-III's whole position changes.

Applies the ORIGINAL admission rules from sweep_cheetah.py, but across the FULL
visible scene rather than only inside the chosen triple, which is the protocol
defect this cell exposed:
    usable   : slowest named factor rho in [0.35, 0.95]
    separated: adjacent gaps among named factors >= 0.08
    clean    : no competitor (harmonic or unnamed DOF) above the fastest named
               factor

    python sweep_delta_ranking.py
"""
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
VISIBLE = [1, 2, 3, 4, 5, 6, 7, 8]          # rootx erased by the camera
NAMED = ["bthigh", "bshin", "ffoot"]
DELTAS = [1, 2, 3, 5, 8, 11, 16, 22, 30, 44, 60, 80]
N_EP, STEPS, BOOT = 40, 1200, 400


def collect():
    from dm_control import suite
    env = suite.load("cheetah", "run")
    spec = env.action_spec()
    QP, EP = [], []
    for e in range(N_EP):
        env.reset()
        a = np.zeros(spec.shape)
        rng = np.random.default_rng(41_000 + e)
        qp = []
        for t in range(BURN_IN + STEPS):
            a = POLICY_RHO * a + POLICY_SIG * np.sqrt(1 - POLICY_RHO ** 2) \
                * rng.standard_normal(spec.shape)
            env.step(np.clip(a, spec.minimum, spec.maximum))
            if t >= BURN_IN:
                qp.append(env.physics.data.qpos.copy())
        QP.append(np.asarray(qp, np.float32))
        EP.append(np.full(len(qp), e))
    return np.concatenate(QP), np.concatenate(EP)


def rho_per_episode(series, ep, delta):
    """Return per-episode (num, den) so the bootstrap can resample episodes."""
    out = []
    for e in np.unique(ep):
        x = series[ep == e]
        if len(x) <= delta:
            continue
        x = x - x.mean()
        out.append((float((x[:-delta] * x[delta:]).sum()), float((x * x).sum())))
    return np.asarray(out)


def main():
    QP, EP = collect()
    print(f"{len(QP)} states, {N_EP} episodes x {STEPS} steps")

    Z = {}
    for i in VISIBLE:
        x = QP[:, i]
        Z[QPOS[i]] = (x - x.mean()) / (x.std() + 1e-9)
    comp = dict(Z)
    for n, z in Z.items():
        s = z ** 2 - 1
        comp[f"He2({n})"] = (s - s.mean()) / (s.std() + 1e-9)
    for a, b in itertools.combinations(Z, 2):
        s = Z[a] * Z[b]
        comp[f"{a}*{b}"] = (s - s.mean()) / (s.std() + 1e-9)
    print(f"{len(comp)} competitors ({len(Z)} DOFs, rest are second order)\n")

    rng = np.random.default_rng(3)
    eps = np.unique(EP)
    boot_idx = [rng.choice(len(eps), size=len(eps), replace=True) for _ in range(BOOT)]

    summary = []
    for d in DELTAS:
        pe = {n: rho_per_episode(z, EP, d) for n, z in comp.items()}
        point = {n: float(v[:, 0].sum() / (v[:, 1].sum() + 1e-12)) for n, v in pe.items()}
        boots = {n: np.array([v[ix, 0].sum() / (v[ix, 1].sum() + 1e-12)
                              for ix in boot_idx]) for n, v in pe.items()}

        dofs = sorted(Z, key=lambda n: -point[n])
        ranks = {n: dofs.index(n) + 1 for n in dofs}
        named_rho = {n: point[n] for n in NAMED}
        slow_named, fast_named = max(named_rho.values()), min(named_rho.values())
        # competitors above the fastest named factor
        above = [n for n in comp
                 if n not in NAMED and point[n] > fast_named]
        n_above_harm = sum(1 for n in above if n not in Z)
        # adjacent gaps among the named triple
        ns = sorted(NAMED, key=lambda n: -point[n])
        gaps = []
        for i in range(len(ns) - 1):
            g = point[ns[i]] - point[ns[i + 1]]
            gb = boots[ns[i]] - boots[ns[i + 1]]
            gaps.append((ns[i], ns[i + 1], g,
                         float(np.percentile(gb, 2.5)), float(np.percentile(gb, 97.5))))

        usable = 0.35 <= slow_named <= 0.95
        separated = all(g >= 0.08 for _, _, g, _, _ in gaps)
        clean = len(above) == 0

        print(f"===== delta = {d} =====")
        print("  8 DOF ranking: " + " > ".join(
            f"{n}({point[n]:.3f})" + ("*" if n in NAMED else "") for n in dofs))
        print(f"  named ranks: " + ", ".join(f"{n}=#{ranks[n]}" for n in NAMED))
        for a, b, g, lo, hi in gaps:
            z0 = "  CROSSES ZERO" if lo < 0 < hi else ""
            print(f"    gap {a}-{b}: {g:+.4f}  CI[{lo:+.4f},{hi:+.4f}]{z0}")
        print(f"  competitors above fastest named: {len(above)}"
              f" ({n_above_harm} of them second order)")
        if above:
            top = sorted(above, key=lambda n: -point[n])[:3]
            print(f"    worst: " + ", ".join(f"{n} {point[n]:.3f}" for n in top))
        print(f"  usable={usable}  separated={separated}  clean={clean}"
              f"   -> {'CANDIDATE' if (usable and separated and clean) else 'no'}")
        print()
        summary.append(dict(delta=d, ranks=ranks, named_rho=named_rho,
                            n_above=len(above), n_above_harmonic=n_above_harm,
                            gaps=[(a, b, g, lo, hi) for a, b, g, lo, hi in gaps],
                            usable=usable, separated=separated, clean=clean,
                            ranking=[(n, point[n]) for n in dofs]))

    print("=" * 62)
    print("SUMMARY: where do the named legs sit, and what blocks them")
    print(f"{'delta':>6} {'bthigh':>7} {'bshin':>7} {'ffoot':>7} {'above':>6} {'verdict':>10}")
    for s in summary:
        v = "CANDIDATE" if (s["usable"] and s["separated"] and s["clean"]) else ""
        print(f"{s['delta']:>6} {'#'+str(s['ranks']['bthigh']):>7} "
              f"{'#'+str(s['ranks']['bshin']):>7} {'#'+str(s['ranks']['ffoot']):>7} "
              f"{s['n_above']:>6} {v:>10}")

    dst = os.path.join(HERE, "..", "..", "results", "paper", "delta_ranking.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(summary, open(dst, "w"), indent=1)
    print("\n->", os.path.abspath(dst))


if __name__ == "__main__":
    main()
