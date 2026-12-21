"""
Step 0: pre-registered spectral qualification of candidate environments (no GPU, no rendering).

Measures per-factor autocorrelation curves rho_i(delta) from real DM-Control state
trajectories under a smooth OU exploration policy, fits relaxation rates lambda_i
(rho_i(delta) ~= exp(-lambda_i * delta)), and classifies every factor pair by the
stride-invariant rate-ratio law:

    safe regime  <=>  lambda_fast / lambda_slow <= 2      (independent of stride)
    delta*        =  ln(r) / (lambda_fast - lambda_slow)  (max-gap stride)

Pre-registered WIN-PAIR criteria v2 (a main environment must have >= 1 pair):
    - regime safe with bootstrap CI  (ratio CI_hi <= 2)
    - grid search over ALL strides delta (not just delta*): delta_best maximizes the
      empirical gap subject to rho_fast >= 0.20 and rho_slow <= 0.97
    - gap at delta_best >= 0.10
    - rate-law sample requirement N_needed = (1-rho_s)(1-rho_f)/(gap^2 * theta^2) <= 20k
      at target angle error theta = 0.1 rad
  (v1 evaluated fixed thresholds at delta* only; algebra shows gap>=0.15 and
   rho_fast>=0.30 at delta* have an empty intersection over the safe regime r<=2 —
   the v1 gate was infeasible by construction, not the environments' failure.)

Outputs: results/paper/step0/{spectrum_results.json, summary.csv, curves_<env>.png, curves.npz}
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import argparse, json, os
import numpy as np

OUT_DIR = str(REPO_ROOT / "results/paper/step0")
BURN_IN = 100          # drop first steps of each episode (transients)
RHO_FIT_HI = 0.995     # ignore log(rho) too close to 1 (noise)
RHO_FIT_LO = 0.25      # stop the exponential fit when curve decays past this
OSC_REBOUND = 0.10     # rebound above running min that ends the fit region
SEED = 0

# ---------------------------------------------------------------- factor defs
def _reacher(qp, qv):
    return {"shoulder_cos": np.cos(qp[0]), "shoulder_sin": np.sin(qp[0]),
            "wrist": qp[1], "shoulder_vel": qv[0], "wrist_vel": qv[1]}

def _cartpole(qp, qv):
    return {"cart": qp[0], "pole_cos": np.cos(qp[1]), "pole_sin": np.sin(qp[1]),
            "cart_vel": qv[0], "pole_vel": qv[1]}

def _point_mass(qp, qv):
    return {"x": qp[0], "y": qp[1], "vx": qv[0], "vy": qv[1]}

def _cheetah(qp, qv):
    # skip rootx (unbounded drift); rootx_vel = forward speed (classic slow factor)
    return {"rootz": qp[1], "rooty": qp[2], "bthigh": qp[3], "fthigh": qp[6],
            "rootx_vel": qv[0], "rooty_vel": qv[2], "bthigh_vel": qv[3]}

def _walker(qp, qv):
    return {"rootz": qp[1], "rooty": qp[2], "right_hip": qp[3], "left_hip": qp[6],
            "rootx_vel": qv[0], "rooty_vel": qv[2]}

ENVS = {
    "reacher":    ("reacher", "easy",     _reacher),
    "cartpole":   ("cartpole", "swingup", _cartpole),
    "point_mass": ("point_mass", "easy",  _point_mass),
    "cheetah":    ("cheetah", "run",      _cheetah),
    "walker":     ("walker", "walk",      _walker),
}
VIS = lambda name: "vel" if name.endswith(("vel", "vx", "vy")) else "pos"

# ---------------------------------------------------------------- collection
def collect(domain, task, extract, n_episodes, T, rng):
    from dm_control import suite
    env = suite.load(domain, task, task_kwargs={"random": int(rng.integers(1 << 30))})
    spec = env.action_spec()
    episodes, names = [], None
    for _ in range(n_episodes):
        ts = env.reset()
        a = np.zeros(spec.shape)
        rows = []
        for _ in range(T + BURN_IN):
            # smooth OU exploration: a <- 0.9 a + noise, clipped to spec
            a = 0.9 * a + 0.6 * np.sqrt(1 - 0.9 ** 2) * rng.standard_normal(spec.shape)
            a_clip = np.clip(a, spec.minimum, spec.maximum)
            ts = env.step(a_clip)
            f = extract(env.physics.data.qpos.copy(), env.physics.data.qvel.copy())
            if names is None:
                names = list(f.keys())
            rows.append([f[k] for k in names])
            if ts.last():
                break
        rows = np.asarray(rows, dtype=np.float64)[BURN_IN:]
        if len(rows) > 200:
            episodes.append(rows)
    return episodes, names

# ------------------------------------------------------- autocorrelation
def episode_curves(episodes, n_factors, max_lag):
    """Per-episode standardized autocorrelation curves: (E, F, max_lag)."""
    E = len(episodes)
    curves = np.full((E, n_factors, max_lag), np.nan)
    for e, ep in enumerate(episodes):
        x = ep - ep.mean(0)
        sd = x.std(0)
        x = x / np.where(sd > 1e-8, sd, 1.0)
        T = len(x)
        for d in range(1, min(max_lag + 1, T - 50)):
            curves[e, :, d - 1] = (x[:-d] * x[d:]).mean(0)
    return curves

def fit_lambda(curve):
    """Through-origin WLS of log rho = -lambda * delta on the initial clean segment.
    Returns (lambda, n_lags_used, oscillatory_flag)."""
    lags = np.arange(1, len(curve) + 1, dtype=np.float64)
    osc = bool(np.nanmin(curve) < -0.15)
    run_min, end = np.inf, 0
    for k, r in enumerate(curve):
        if not np.isfinite(r) or r <= RHO_FIT_LO:
            break
        if r < run_min:
            run_min = r
        elif r > run_min + OSC_REBOUND:      # oscillation rebound: stop fitting
            osc = True
            break
        end = k + 1
    sel = slice(0, end)
    r, d = curve[sel], lags[sel]
    m = np.isfinite(r) & (r > RHO_FIT_LO) & (r < RHO_FIT_HI)
    if m.sum() < 3:
        m = np.isfinite(r) & (r > 0)          # ultra-slow factor: use what exists
        if m.sum() < 3:
            return np.nan, 0, osc
    lam = -np.sum(d[m] * np.log(r[m])) / np.sum(d[m] ** 2)
    return max(lam, 1e-6), int(m.sum()), osc

def pooled(curves):                            # mean over episodes, ignoring nans
    return np.nanmean(curves, axis=0)

# ------------------------------------------------------- pair analysis
def analyze_pairs(names, pool, lam, osc, boot_lams, max_lag):
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if not (np.isfinite(lam[i]) and np.isfinite(lam[j])):
                continue
            s, f = (i, j) if lam[i] <= lam[j] else (j, i)   # s slow, f fast
            ls, lf = lam[s], lam[f]
            ratio = lf / ls
            bs = boot_lams[:, f] / boot_lams[:, s]
            bs = bs[np.isfinite(bs)]
            lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) > 20 else (np.nan, np.nan))
            regime = ("safe" if hi <= 2.0 else "dangerous" if lo >= 2.0 else "boundary") \
                     if np.isfinite(hi) else "unknown"
            dstar = np.log(ratio) / (lf - ls) if lf > ls else np.nan

            # ---- criteria v2: grid search over the EMPIRICAL curves ----
            cs, cf = pool[s], pool[f]
            best = None                     # (delta, gap, rho_s, rho_f)
            for d in range(1, max_lag + 1):
                rs_, rf_ = cs[d - 1], cf[d - 1]
                if not (np.isfinite(rs_) and np.isfinite(rf_)):
                    break
                if rf_ < 0.20 or rs_ > 0.97:
                    continue
                g = rs_ - rf_
                if best is None or g > best[1]:
                    best = (d, float(g), float(rs_), float(rf_))
            if best is not None:
                d_b, gap_b, rs_b, rf_b = best
                n_needed = (1 - rs_b) * (1 - rf_b) / (max(gap_b, 1e-9) ** 2 * 0.1 ** 2)
            else:
                d_b, gap_b, rs_b, rf_b, n_needed = None, np.nan, np.nan, np.nan, np.inf
            win = (regime == "safe" and best is not None
                   and gap_b >= 0.10 and n_needed <= 20000)
            out.append({
                "slow": names[s], "fast": names[f],
                "vis": f"{VIS(names[s])}-{VIS(names[f])}",
                "lam_slow": round(float(ls), 6), "lam_fast": round(float(lf), 6),
                "ratio": round(float(ratio), 3),
                "ratio_ci": [round(float(lo), 3), round(float(hi), 3)],
                "regime": regime, "oscillatory": bool(osc[s] or osc[f]),
                "delta_star": round(float(dstar), 1) if np.isfinite(dstar) else None,
                "delta_best": d_b,
                "rho_slow_b": round(rs_b, 3) if np.isfinite(rs_b) else None,
                "rho_fast_b": round(rf_b, 3) if np.isfinite(rf_b) else None,
                "gap_best": round(gap_b, 3) if np.isfinite(gap_b) else None,
                "N_needed": int(n_needed) if np.isfinite(n_needed) else None,
                "WIN_PAIR": bool(win),
            })
    return out

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--max-lag", type=int, default=500)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--envs", nargs="*", default=["reacher", "cartpole", "point_mass", "cheetah"])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    results, npz, csv_rows = {}, {}, []
    for key in args.envs:
        domain, task, extract = ENVS[key]
        print(f"\n=== {key} ({domain}:{task}) — collecting {args.episodes}x{args.steps} steps ===", flush=True)
        episodes, names = collect(domain, task, extract, args.episodes, args.steps, rng)
        curves = episode_curves(episodes, len(names), args.max_lag)
        pool = pooled(curves)
        fits = [fit_lambda(pool[i]) for i in range(len(names))]
        lam = np.array([f[0] for f in fits]); osc = [f[2] for f in fits]

        boot = np.full((args.boot, len(names)), np.nan)
        E = curves.shape[0]
        for b in range(args.boot):
            idx = rng.integers(0, E, size=E)
            pb = pooled(curves[idx])
            boot[b] = [fit_lambda(pb[i])[0] for i in range(len(names))]

        pairs = analyze_pairs(names, pool, lam, osc, boot, args.max_lag)
        wins = [p for p in pairs if p["WIN_PAIR"]]
        verdict = max(wins, key=lambda p: p["gap_best"]) if wins else None
        results[key] = {
            "factors": {n: {"lambda": round(float(lam[i]), 6), "oscillatory": bool(osc[i]),
                            "rho_at_1": round(float(pool[i][0]), 4)}
                        for i, n in enumerate(names)},
            "pairs": pairs,
            "verdict": ("PASS: best win-pair "
                        f"{verdict['slow']}/{verdict['fast']} gap={verdict['gap_best']} "
                        f"at delta={verdict['delta_best']} (N_needed={verdict['N_needed']})")
                       if verdict else "FAIL: no pre-registered win pair",
        }
        npz[f"{key}_pool"] = pool; npz[f"{key}_names"] = np.array(names)
        for p in pairs:
            csv_rows.append([key, p["slow"], p["fast"], p["vis"], p["lam_slow"], p["lam_fast"],
                             p["ratio"], p["ratio_ci"][0], p["ratio_ci"][1], p["regime"],
                             p["oscillatory"], p["delta_best"], p["rho_slow_b"],
                             p["rho_fast_b"], p["gap_best"], p["N_needed"], p["WIN_PAIR"]])
        print(f"  factors: " + ", ".join(f"{n}(lam={lam[i]:.4g}{'~osc' if osc[i] else ''})"
                                         for i, n in enumerate(names)), flush=True)
        print(f"  VERDICT: {results[key]['verdict']}", flush=True)

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 4))
            for i, n in enumerate(names):
                ax.plot(np.arange(1, args.max_lag + 1), pool[i], label=n, lw=1.4)
            ax.axhline(0, color="gray", lw=0.6)
            if verdict:
                ax.axvline(verdict["delta_best"], color="k", ls="--", lw=1,
                           label=f"delta_best={verdict['delta_best']}")
            ax.set_xlabel("stride delta (control steps)"); ax.set_ylabel("autocorrelation rho(delta)")
            ax.set_title(f"{key}: factor autocorrelation curves")
            ax.legend(fontsize=7); fig.tight_layout()
            fig.savefig(os.path.join(OUT_DIR, f"curves_{key}.png"), dpi=150); plt.close(fig)
        except Exception as e:
            print(f"  (plot skipped: {e})", flush=True)

    # ---- MERGE-write: never clobber other envs' results (lesson from the walker
    # overwrite accident of 2026-07-21) ----
    jpath = os.path.join(OUT_DIR, "spectrum_results.json")
    merged = json.load(open(jpath)) if os.path.exists(jpath) else {}
    merged.update(results)
    with open(jpath, "w") as f:
        json.dump(merged, f, indent=2)

    npz_path = os.path.join(OUT_DIR, "curves.npz")
    if os.path.exists(npz_path):
        prev = dict(np.load(npz_path, allow_pickle=True))
        prev.update(npz)
        npz = prev
    np.savez(npz_path, **npz)

    # CSV is regenerated wholesale from the merged JSON (single source of truth)
    header = ("env,slow,fast,vis,lam_slow,lam_fast,ratio,ci_lo,ci_hi,regime,osc,"
              "delta_best,rho_slow,rho_fast,gap_best,N_needed,WIN_PAIR")
    with open(os.path.join(OUT_DIR, "summary.csv"), "w") as f:
        f.write(header + "\n")
        for env, v in merged.items():
            for p in v["pairs"]:
                f.write(",".join(str(x) for x in [
                    env, p["slow"], p["fast"], p["vis"], p["lam_slow"], p["lam_fast"],
                    p["ratio"], p["ratio_ci"][0], p["ratio_ci"][1], p["regime"],
                    p["oscillatory"], p["delta_best"], p["rho_slow_b"], p["rho_fast_b"],
                    p["gap_best"], p["N_needed"], p["WIN_PAIR"]]) + "\n")

    print("\n================ STEP 0 VERDICTS ================", flush=True)
    for k, v in results.items():
        print(f"  {k:>11s}: {v['verdict']}", flush=True)
    print(f"\nSaved -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
