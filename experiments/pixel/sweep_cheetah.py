"""
Rescue sweep for Cell-III: is there a (factor subset, stride) for cheetah whose
measured competitor ladder is clean AND whose spectral gap is usable?

Why this exists. The full-scale Cell-III data (delta=11, quartet) came back with
six open rungs and the two slowest modes in the whole ladder being harmonics.
The cause is rooty: kurtosis 128 with p99/std only 2.13, i.e. the pitch angle is
dominated by rare tumbles. A tumble lasts far longer than the stride, so
rooty^2 essentially encodes "am I mid-tumble", whose autocorrelation is ~1. That
is a property of the factor under this pinned policy, not of the rendering or
the stride, so it cannot be tuned away; the factor has to go.

State only: no rendering, so this is fast. The pinned exploration policy and the
factor definitions are byte-identical to gen_traj_data.py, so any subset this
sweep certifies transfers directly to a pixel run.

Selection criteria, pre-registered here before looking at the output:
  clean   : every He2/He11 competitor of the subset ranks BELOW the subset's
            fastest factor at that stride
  usable  : slowest factor rho in [0.35, 0.95] (informative but not saturated),
            and adjacent-factor rho gaps >= 0.08 (below that the pair is a
            near-tie and only a subspace claim is available)
  robust  : max kurtosis over the subset <= 5 (no tumble contamination)

    python experiments/pixel/sweep_cheetah.py --workers 32
"""
import argparse, itertools, json, os, sys

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "glfw")
else:
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from scipy.stats import kurtosis

BURN_IN = 100
POLICY_RHO, POLICY_SIG = 0.9, 0.6

# every bounded cheetah pos factor; rootx is unbounded forward drift, excluded
ALL = {"rootz": 1, "rooty": 2, "bthigh": 3, "bshin": 4, "bfoot": 5,
       "fthigh": 6, "fshin": 7, "ffoot": 8}
STRIDES = [5, 8, 11, 15, 20, 30, 45, 60]


def run_episode(args):
    ep_seed, steps = args
    from dm_control import suite
    env = suite.load("cheetah", "run", task_kwargs={"random": ep_seed})
    spec = env.action_spec()
    rng = np.random.default_rng(ep_seed)
    a = np.zeros(spec.shape)
    env.reset()
    rows = []
    for t in range(BURN_IN + steps):
        a = POLICY_RHO * a + POLICY_SIG * np.sqrt(1 - POLICY_RHO ** 2) \
            * rng.standard_normal(spec.shape)
        ts = env.step(np.clip(a, spec.minimum, spec.maximum))
        if t >= BURN_IN:
            rows.append(env.physics.data.qpos[list(ALL.values())].copy())
        if ts.last():
            break
    return np.asarray(rows, np.float64)


def acf(a, b):
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    return float((a * b).mean())


def ladder(eps, idx, names, delta):
    """Pooled within-episode ACF at `delta` for factors and their He2/He11."""
    A = np.concatenate([e[:-delta, idx] for e in eps])
    B = np.concatenate([e[delta:, idx] for e in eps])
    out = {nm: acf(A[:, i], B[:, i]) for i, nm in enumerate(names)}
    for i, nm in enumerate(names):
        out[f"He2({nm})"] = acf(A[:, i] ** 2, B[:, i] ** 2)
    for i, j in itertools.combinations(range(len(names)), 2):
        out[f"He11({names[i]},{names[j]})"] = acf(A[:, i] * A[:, j],
                                                  B[:, i] * B[:, j])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default="/scratch/data/cheetah_sweep.json")
    args = ap.parse_args()

    jobs = [(9000 + i, args.steps) for i in range(args.episodes)]
    if args.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers) as pool:
            eps = pool.map(run_episode, jobs)
    else:
        eps = [run_episode(j) for j in jobs]
    print(f"{len(eps)} episodes x {len(eps[0])} steps, {len(ALL)} factors\n")

    flat = np.concatenate(eps)
    kurt = {nm: float(kurtosis(flat[:, i])) for i, nm in enumerate(ALL)}
    print(f"{'factor':10s} {'std':>8s} {'kurt':>9s} {'max/std':>8s}   污染?")
    for i, nm in enumerate(ALL):
        col = flat[:, i]
        bad = "  <-- 重尾，翻滚污染" if kurt[nm] > 5 else ""
        print(f"{nm:10s} {col.std():8.3f} {kurt[nm]:9.2f} "
              f"{np.abs(col - col.mean()).max()/col.std():8.1f}{bad}")

    clean_names = [nm for nm in ALL if kurt[nm] <= 5.0]
    print(f"\n未被污染的因子: {clean_names}\n")

    results = []
    for n in (2, 3, 4):
        for subset in itertools.combinations(clean_names, n):
            idx = [list(ALL).index(s) for s in subset]
            for delta in STRIDES:
                L = ladder(eps, idx, list(subset), delta)
                fac = sorted(((L[s], s) for s in subset), reverse=True)
                rhos = [r for r, _ in fac]
                comp = {k: v for k, v in L.items() if k not in subset}
                worst = max(comp.values())
                gaps = [rhos[i] - rhos[i + 1] for i in range(len(rhos) - 1)]
                results.append(dict(
                    subset=list(subset), delta=delta,
                    rhos=[round(r, 3) for r in rhos],
                    order=[s for _, s in fac],
                    margin=round(rhos[-1] - worst, 3),       # >0 means clean
                    min_gap=round(min(gaps), 3),
                    n_open=sum(v > rhos[-1] for v in comp.values()),
                    top_comp=max(comp, key=comp.get)))

    json.dump(dict(kurtosis=kurt, results=results), open(args.out, "w"), indent=1)

    ok = [r for r in results
          if r["n_open"] == 0 and r["min_gap"] >= 0.08
          and 0.35 <= r["rhos"][-1] and r["rhos"][0] <= 0.95]
    ok.sort(key=lambda r: (-len(r["subset"]), -r["min_gap"]))
    print("=== 同时满足 干净 + 有间隔 + 可用范围 的候选 (按 n 降序, 间隔降序) ===")
    if not ok:
        print("  没有候选通过全部三条")
    for r in ok[:15]:
        print(f"  n={len(r['subset'])} delta={r['delta']:3d} "
              f"{'+'.join(r['order']):32s} rho={r['rhos']} "
              f"margin={r['margin']:+.3f} min_gap={r['min_gap']:.3f}")
    print(f"\n完整结果 -> {args.out}")


if __name__ == "__main__":
    main()
