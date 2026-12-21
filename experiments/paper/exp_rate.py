"""
Experiment R (rate law): finite-sample inverse-gap recovery rate.

Theory (linear-Gaussian 2D OU, the exact setting of the axis-selection lemma):
minimizing the weighted / diagonal-predictor loss over Q(theta) in O(2) recovers the
axes (theta=0), but with a finite trajectory of N pairs the empirical minimizer theta_hat
fluctuates. We DERIVE and here CONFIRM the closed-form law

    RMS(theta_hat)  ~=  sqrt((1-rho1)(1-rho2)) / [ (rho1 - rho2) * sqrt(N) ].

Key structural facts this validates:
  (1) 1/sqrt(N) statistical rate (slope -1/2 in log N),
  (2) inverse-gap 1/(rho1 - rho2) dependence (slope -1 in log Delta_rho),
  (3) the LOSS-weight anisotropy (w1 - w2) only needs to be > 0 to break the tie -- it
      does NOT change the rate (theta_hat is independent of w magnitude). This corrects a
      naive reading of "|theta| <= noise / G" with G=(rho1-rho2)(w1-w2).
Both the fixed-weight weighted loss and the closed-form diagonal predictor are measured.

Pure numpy/torch stats, runs in seconds on CPU.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, json
import numpy as np

RNG = np.random.default_rng(0)
OUT_DIR = str(REPO_ROOT / "results/paper/rate")
os.makedirs(OUT_DIR, exist_ok=True)

THETAS = np.linspace(-0.6, 0.6, 4801)  # fine grid near the correct basin (axes at 0)
COS, SIN = np.cos(THETAS), np.sin(THETAS)


def draw_stats(rho, N, rng):
    """Return the three 2x2 empirical moment matrices from N OU pairs:
    Czz=<z z^T>, Czzp=<z z'^T>, Czpzp=<z' z'^T>, plus the slowness Mhat=<Delta Delta^T>.
    All per-theta second moments follow from these via 2x2 rotations -- no per-sample loop."""
    rho = np.asarray(rho)
    z = rng.standard_normal((N, 2))
    eps = rng.standard_normal((N, 2))
    zp = rho * z + np.sqrt(1 - rho ** 2) * eps
    Czz = (z.T @ z) / N
    Czzp = (z.T @ zp) / N
    Czpzp = (zp.T @ zp) / N
    d = zp - z
    Mhat = (d.T @ d) / N               # E[Mhat] = 2 diag(1-rho)
    return Czz, Czzp, Czpzp, Mhat


def _rot_diag(A, C, S, j):
    """Diagonal entry j of Q(theta) A Q(theta)^T, vectorized over theta grid (C,S arrays).
    Q rows: row0=(c,-s), row1=(s,c). Works for symmetric or asymmetric A."""
    a00, a01, a10, a11 = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
    if j == 0:   # row0 A row0^T = c^2 a00 - cs(a01+a10) + s^2 a11
        return C * C * a00 - C * S * (a01 + a10) + S * S * a11
    else:        # row1 A row1^T = s^2 a00 + sc(a01+a10) + c^2 a11
        return S * S * a00 + S * C * (a01 + a10) + C * C * a11


def angle_weighted(Mhat, w):
    """theta_hat minimizing the fixed-weight weighted loss over Q(theta).
    L_w(theta)/2 = w1*S1(theta) + w2*S2(theta), Sj = row_j(Q) Mhat row_j(Q)^T."""
    S1 = _rot_diag(Mhat, COS, SIN, 0)
    S2 = _rot_diag(Mhat, COS, SIN, 1)
    L = w[0] * S1 + w[1] * S2
    return THETAS[np.argmin(L)]


def angle_diag(Czz, Czzp, Czpzp):
    """theta_hat minimizing the closed-form diagonal-predictor prediction loss over Q(theta).
    For h=Q(theta)z: per-output j, w_j=<y_j y'_j>/<y_j^2>, loss_j=<y'_j^2> - <y_j y'_j>^2/<y_j^2>.
    All three moments are diagonals of rotated 2x2 matrices -> fully vectorized over the grid."""
    loss = np.zeros_like(THETAS)
    for j in (0, 1):
        m_yy = _rot_diag(Czz, COS, SIN, j)
        m_yyp = _rot_diag(Czzp, COS, SIN, j)
        m_ypyp = _rot_diag(Czpzp, COS, SIN, j)
        loss += m_ypyp - m_yyp ** 2 / (m_yy + 1e-12)
    return THETAS[np.argmin(loss)]


def rms_angle(rho, w, N, M, rng, do_diag=True):
    tw, td = [], []
    for _ in range(M):
        Czz, Czzp, Czpzp, Mhat = draw_stats(rho, N, rng)
        tw.append(angle_weighted(Mhat, w))
        if do_diag:
            td.append(angle_diag(Czz, Czzp, Czpzp))
    tw = np.array(tw)
    out = {"rms_weighted": float(np.sqrt(np.mean(tw ** 2))),
           "bias_weighted": float(np.mean(tw))}
    if do_diag:
        td = np.array(td)
        out["rms_diag"] = float(np.sqrt(np.mean(td ** 2)))
        out["bias_diag"] = float(np.mean(td))
    return out


def predicted_rms(rho, N):
    return np.sqrt((1 - rho[0]) * (1 - rho[1])) / (abs(rho[0] - rho[1]) * np.sqrt(N))


def main():
    results = {"meta": {"thetas_grid": [float(THETAS[0]), float(THETAS[-1]), len(THETAS)]}}

    # ---- Sweep 1: N (fixed rho=(0.9,0.6), w=(2,1)) : expect slope -1/2 ----
    rho = [0.9, 0.6]; w = [2.0, 1.0]; M = 3000
    Ns = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]
    sweepN = []
    for N in Ns:
        r = rms_angle(rho, w, N, M, RNG, do_diag=(N <= 20000))
        r.update({"N": N, "predicted": float(predicted_rms(rho, N))})
        sweepN.append(r)
        print(f"[N] N={N:6d}  rms_w={r['rms_weighted']:.5f}  pred={r['predicted']:.5f}"
              + (f"  rms_diag={r.get('rms_diag', float('nan')):.5f}" if 'rms_diag' in r else ""),
              flush=True)
    results["sweep_N"] = {"rho": rho, "w": w, "M": M, "data": sweepN}

    # slope of log(rms) vs log(N)
    lgN = np.log(np.array(Ns))
    lgR = np.log(np.array([d["rms_weighted"] for d in sweepN]))
    sN = float(np.polyfit(lgN, lgR, 1)[0])
    results["sweep_N"]["loglog_slope"] = sN
    print(f"  -> log-log slope in N = {sN:.3f} (expected -0.5)", flush=True)

    # ---- Sweep 2: Delta_rho (fixed mean rho=0.75, N=2000, w=(2,1)) : expect slope -1 in gap ----
    N = 2000; w = [2.0, 1.0]; M = 3000
    gaps = [0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.45]
    sweepG = []
    for g in gaps:
        rho_g = [0.75 + g / 2, 0.75 - g / 2]
        r = rms_angle(rho_g, w, N, M, RNG)
        r.update({"gap": g, "rho": rho_g, "predicted": float(predicted_rms(rho_g, N))})
        sweepG.append(r)
        print(f"[G] gap={g:.2f} rho={rho_g}  rms_w={r['rms_weighted']:.5f} "
              f"rms_diag={r['rms_diag']:.5f}  pred={r['predicted']:.5f}", flush=True)
    results["sweep_gap"] = {"N": N, "w": w, "M": M, "data": sweepG}
    lgG = np.log(np.array(gaps))
    lgR = np.log(np.array([d["rms_weighted"] for d in sweepG]))
    sG = float(np.polyfit(lgG, lgR, 1)[0])
    results["sweep_gap"]["loglog_slope"] = sG
    print(f"  -> log-log slope in gap = {sG:.3f} (expected -1.0)", flush=True)

    # ---- Sweep 3: Delta_w (fixed rho=(0.9,0.6), N=2000) : expect NO effect on rate ----
    N = 2000; rho = [0.9, 0.6]; M = 3000
    dws = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    sweepW = []
    for u in dws:
        w_u = [1.0 + u, 1.0]
        r = rms_angle(rho, w_u, N, M, RNG, do_diag=False)
        r.update({"dw": u, "w": w_u})
        sweepW.append(r)
        print(f"[W] dw={u:.2f} w={w_u}  rms_w={r['rms_weighted']:.5f}", flush=True)
    results["sweep_w"] = {"N": N, "rho": rho, "M": M, "data": sweepW,
                          "predicted_const": float(predicted_rms(rho, N))}
    rms_w_vals = [d["rms_weighted"] for d in sweepW]
    results["sweep_w"]["cv"] = float(np.std(rms_w_vals) / np.mean(rms_w_vals))
    print(f"  -> rms across dw: mean={np.mean(rms_w_vals):.5f} cv={results['sweep_w']['cv']:.3f} "
          f"(expected ~flat; pred={predicted_rms(rho, N):.5f})", flush=True)

    with open(os.path.join(OUT_DIR, "rate_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {OUT_DIR}/rate_results.json", flush=True)


if __name__ == "__main__":
    main()
