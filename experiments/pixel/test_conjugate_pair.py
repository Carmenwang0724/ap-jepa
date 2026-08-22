"""Is the degenerate leg pair a rotational block? State-only, CPU-only.

The full-pose analysis found bthigh and fshin spectrally inseparable (gap CI
crossing zero in every batch at every stride) and the block test found their
2D subspace recovered while the axes inside are arbitrary. Two readings:
  structural: the pair is a coupled oscillator, i.e. the lag-1 dynamics on
      their plane has a COMPLEX-conjugate eigenvalue pair, so both real
      coordinates share one autocorrelation envelope at every lag and the
      degeneracy can never be resolved by any stride;
  accidental: two unrelated joints happen to sit at nearby rho, and some
      policy or stride could in principle separate them.
The lag-1 VAR distinguishes these: complex eigenvalues on the pair's plane
mean structural. Predictions C1-C3 are registered in AUDIT.md before running.

No rendering, no GPU: pure MuJoCo physics through dm_control suite, the same
pinned OU policy as every cheetah dataset (BURN_IN, POLICY_RHO, POLICY_SIG
imported from gen_traj_data so the conventions cannot drift).

    python test_conjugate_pair.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_traj_data import BURN_IN, POLICY_RHO, POLICY_SIG      # noqa: E402

QPOS = ["rootx", "rootz", "rooty",
        "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
IDX = {n: i for i, n in enumerate(QPOS)}
PAIRS = [("bthigh", "fshin", "degenerate pair"),
         ("bfoot", "bshin", "second near-degenerate pair"),
         ("rootz", "bthigh", "well-separated CONTROL")]
N_EP, STEPS, BOOT = 40, 1000, 1000


def collect():
    from dm_control import suite
    env = suite.load("cheetah", "run")
    spec = env.action_spec()
    QP, EP = [], []
    for e in range(N_EP):
        env.reset()
        a = np.zeros(spec.shape)
        rng = np.random.default_rng(61_000 + e)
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


def var_fit(X, ep, eps_used, lag=1):
    """Pooled lag-`lag` VAR on per-episode-demeaned pairs: A = C_lag C_0^{-1}."""
    C0 = np.zeros((2, 2))
    Cl = np.zeros((2, 2))
    for e in eps_used:
        x = X[ep == e]
        if len(x) <= lag:
            continue
        x = x - x.mean(0)
        C0 += x.T @ x
        Cl += x[lag:].T @ x[:-lag]
    A = Cl @ np.linalg.inv(C0 + 1e-9 * np.eye(2))
    return A


def eig_class(A):
    tr, det = np.trace(A), np.linalg.det(A)
    disc = (tr / 2) ** 2 - det
    if disc < 0:
        mod = np.sqrt(det)
        omega = np.arctan2(np.sqrt(-disc), tr / 2)
        return "complex", float(mod), float(omega)
    ev = np.linalg.eigvals(A).real
    return "real", float(np.max(np.abs(ev))), 0.0


def crosscorr(X, ep, max_lag=40):
    out = {}
    for tau in range(-max_lag, max_lag + 1):
        num = den = 0.0
        for e in np.unique(ep):
            x = X[ep == e]
            x = (x - x.mean(0)) / (x.std(0) + 1e-9)
            a, b = x[:, 0], x[:, 1]
            if tau >= 0:
                v = a[: len(a) - tau] * b[tau:]
            else:
                v = a[-tau:] * b[: len(b) + tau]
            num += v.sum(); den += len(v)
        out[tau] = float(num / den)
    return out


def main():
    QP, EP = collect()
    eps = np.unique(EP)
    print(f"{len(QP)} states, {N_EP} episodes x {STEPS} steps (state-only)")
    rng = np.random.default_rng(11)
    draws = [rng.choice(eps, size=len(eps), replace=True) for _ in range(BOOT)]

    result = {}
    for a, b, note in PAIRS:
        X = QP[:, [IDX[a], IDX[b]]].astype(np.float64)
        A1 = var_fit(X, EP, eps, lag=1)
        cls, mod, omega = eig_class(A1)
        frac_cx = np.mean([eig_class(var_fit(X, EP, d, lag=1))[0] == "complex"
                           for d in draws])
        A11 = var_fit(X, EP, eps, lag=11)
        cls11 = eig_class(A11)[0]
        cc = crosscorr(X, EP)
        peak_tau = max(cc, key=lambda t: abs(cc[t]))
        result[f"{a}|{b}"] = dict(
            note=note, lag1_class=cls, modulus=mod, omega=omega,
            period_steps=(2 * np.pi / omega if omega > 0 else None),
            boot_complex_frac=float(frac_cx), lag11_class=cls11,
            cc_peak_tau=int(peak_tau), cc_peak=cc[peak_tau], cc_zero=cc[0])
        per = f"{2*np.pi/omega:6.1f}" if omega > 0 else "     -"
        print(f"\n--- {a}|{b}  ({note})")
        print(f"  lag-1 VAR: {cls}  |lambda|={mod:.4f}  omega={omega:.4f}"
              f"  period={per} steps")
        print(f"  bootstrap complex fraction: {frac_cx:.3f}   lag-11: {cls11}")
        print(f"  cross-corr: peak {cc[peak_tau]:+.3f} at tau={peak_tau}"
              f"   (tau=0: {cc[0]:+.3f})")

    dst = os.path.join(HERE, "..", "..", "results", "paper", "conjugate_test.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(result, open(dst, "w"), indent=1)
    print("\n->", os.path.abspath(dst))


if __name__ == "__main__":
    main()
