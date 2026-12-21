"""
Step 0.75: mode-competition gate (the corrected last CPU gate before GPU).

Fixes the structural blind spot of step0p5: the replay's mixing exposed ONLY the target
factors, silencing mode competition. Pixel observations expose ALL factors, and under
whitening the optimum is the top-n slowest ADMISSIBLE modes (paper's spectral lemma).

Part A — nonparametric mode ladder (no OU idealization):
  For each env, build mode SERIES directly from collected state trajectories:
    degree-1: standardized factors x_i
    He2:      (x_i^2 - 1)/sqrt(2)         (squared standardized series)
    He11:     x_i * x_j                   (pairwise product series)
  Measure each mode's autocorrelation curve empirically, rank modes by rho(delta) at the
  target stride, and check whether the TARGET factors occupy top-n under
  (a) whitening-admissible = all modes, (b) SIGReg-admissible = degree-1 only.

Part B — full-state synthetic replay (mode competition ON):
  z = ALL 5 reacher factors at measured rho(delta=7) = [0.92, 0.848, 0.834, 0.617, 0.496].
  (a) n_latent=2 + whitening  -> PREDICT: latent encodes positions; velocities excluded.
  (b) n_latent=5 + gaussianity-> PREDICT: all five recovered; velocity pair ordered.

CPU only. Outputs -> results/paper/step0p75/
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step0_spectrum import ENVS, collect, episode_curves, pooled, fit_lambda, BURN_IN  # noqa

SYN = str(REPO_ROOT / "experiments/synthetic_ou")
sys.path.insert(0, SYN)

OUT_DIR = str(REPO_ROOT / "results/paper/step0p75")
os.makedirs(OUT_DIR, exist_ok=True)

TARGETS = {
    # env: (delta, n_latent, target factor names, all-factor names in ladder order irrelevant)
    "reacher":  dict(delta=7,  n=5, targets=["wrist", "shoulder_cos", "shoulder_sin",
                                             "shoulder_vel", "wrist_vel"]),
    "cartpole": dict(delta=30, n=2, targets=["cart", "pole_cos"]),
}


# ---------------------------------------------------------------- Part A
def mode_series(ep):
    """ep: (T, F) standardized per episode -> dict name->series for deg1, He2, He11."""
    x = ep - ep.mean(0)
    sd = x.std(0)
    x = x / np.where(sd > 1e-8, sd, 1.0)
    return x


def build_mode_curves(episodes, names, max_lag):
    F = len(names)
    mode_names, cols = [], []
    for i, n in enumerate(names):
        mode_names.append(n); cols.append(("d1", i, i))
    for i, n in enumerate(names):
        mode_names.append(f"He2({n})"); cols.append(("he2", i, i))
    for i in range(F):
        for j in range(i + 1, F):
            mode_names.append(f"He11({names[i]},{names[j]})"); cols.append(("he11", i, j))
    E = len(episodes)
    L = max_lag
    curves = np.full((E, len(mode_names), L), np.nan)
    for e, ep in enumerate(episodes):
        x = mode_series(ep)
        series = []
        for kind, i, j in cols:
            if kind == "d1":
                s = x[:, i]
            elif kind == "he2":
                s = (x[:, i] ** 2 - 1.0) / np.sqrt(2.0)
            else:
                s = x[:, i] * x[:, j]
            series.append(s)
        S = np.stack(series, 1)                     # (T, M)
        S = S - S.mean(0)
        sd = S.std(0)
        S = S / np.where(sd > 1e-8, sd, 1.0)
        T = len(S)
        for d in range(1, min(L + 1, T - 50)):
            curves[e, :, d - 1] = (S[:-d] * S[d:]).mean(0)
    return mode_names, curves


def ladder_analysis(env_key, episodes, names, max_lag=200):
    cfg = TARGETS[env_key]
    delta, n, targets = cfg["delta"], cfg["n"], cfg["targets"]
    mode_names, curves = build_mode_curves(episodes, names, max_lag)
    pool = pooled(curves)
    rho_at = pool[:, delta - 1]
    order = np.argsort(-rho_at)                     # slowest (highest rho) first
    ladder = [(mode_names[k], float(rho_at[k])) for k in order]

    deg1 = [m for m in mode_names if not m.startswith("He")]
    top_w = [mode_names[k] for k in order[:n]]                       # whitening-admissible top-n
    top_s = [m for m, _ in sorted(((mn, r) for mn, r in zip(mode_names, rho_at)
                                   if mn in deg1), key=lambda t: -t[1])][:n]  # SIGReg top-n
    verdict = {
        "delta": delta, "n_latent": n, "targets": targets,
        "ladder_top10": ladder[:10],
        "whitening_top_n": top_w,
        "sigreg_top_n": top_s,
        "targets_in_whitening_topn": sorted(set(targets) & set(top_w)),
        "targets_excluded_whitening": sorted(set(targets) - set(top_w)),
        "sigreg_topn_equals_targets": sorted(top_s) == sorted(targets),
    }
    return verdict


# ---------------------------------------------------------------- Part B
def replay_full_state(rho_vec, n_latent, reg, seed, steps=12000, device="cpu"):
    import torch
    from data import MixingFunction
    from losses import whitening_loss, gaussianity_loss
    from scipy.optimize import linear_sum_assignment
    n_z = len(rho_vec)
    rho = torch.tensor(rho_vec, dtype=torch.float32)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = MixingFunction(n_z, 5 * n_z, seed=0).to(device)
    torch.manual_seed(seed); np.random.seed(seed)
    import torch.nn as nn
    enc = nn.Sequential(nn.Linear(5 * n_z, 64), nn.LeakyReLU(0.2),
                        nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, n_latent))
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    loss_fn = gaussianity_loss if reg == "gaussianity" else whitening_loss
    for step in range(steps):
        z = torch.randn(512, n_z)
        zp = rho * z + noise * torch.randn(512, n_z)
        with torch.no_grad():
            x, xp = mixing(z), mixing(zp)
        y, yp = enc(x), enc(xp)
        w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)      # diagonal predictor
        loss = loss_fn(w * y, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(20000, n_z)
        h = enc(mixing(z_ev)).numpy(); zn = z_ev.numpy()
    C = np.zeros((n_latent, n_z))
    for i in range(n_latent):
        for j in range(n_z):
            C[i, j] = abs(np.corrcoef(h[:, i], zn[:, j])[0, 1])
    ri, ci = linear_sum_assignment(-C)
    per_factor_best = C.max(0).tolist()               # each true factor's best |corr| in latent
    return {"per_factor_best_corr": [round(v, 3) for v in per_factor_best],
            "matched_mcc": round(float(C[ri, ci].mean()), 3),
            "matched_pairs": [[int(r), int(c), round(float(C[r, c]), 3)] for r, c in zip(ri, ci)]}


def main():
    rng = np.random.default_rng(0)
    out = {}

    # ---------- Part A: mode ladders ----------
    for key in ["reacher", "cartpole"]:
        domain, task, extract = ENVS[key]
        print(f"\n=== Part A [{key}] collecting ===", flush=True)
        episodes, names = collect(domain, task, extract, 30, 1000, rng)
        v = ladder_analysis(key, episodes, names)
        out[f"ladder_{key}"] = v
        print(f"  ladder top-10 @ delta={v['delta']}:", flush=True)
        for m, r in v["ladder_top10"]:
            tag = " <-- TARGET" if m in v["targets"] else ""
            print(f"    {m:>28s}  rho={r:.3f}{tag}", flush=True)
        print(f"  whitening top-{v['n_latent']}: {v['whitening_top_n']}", flush=True)
        print(f"  targets excluded under whitening: {v['targets_excluded_whitening']}", flush=True)
        print(f"  SIGReg top-{v['n_latent']} == targets? {v['sigreg_topn_equals_targets']}"
              f"  ({v['sigreg_top_n']})", flush=True)

    # ---------- Part B: full-state replay ----------
    # measured reacher rho at delta=7: e^{-7 lambda_i}
    lam = {"wrist": 0.011886, "shoulder_sin": 0.023605, "shoulder_cos": 0.025939,
           "shoulder_vel": 0.068935, "wrist_vel": 0.100093}
    fnames = ["wrist", "shoulder_sin", "shoulder_cos", "shoulder_vel", "wrist_vel"]
    rho7 = [float(np.exp(-7 * lam[k])) for k in fnames]
    print(f"\n=== Part B: full-state replay, rho(delta=7) = {[round(r,3) for r in rho7]} ===",
          flush=True)
    B = {"factors": fnames, "rho": [round(r, 3) for r in rho7], "runs": []}
    for cond, n_latent, reg, seeds in [("n2_whitening", 2, "whitening", [0, 1, 2]),
                                       ("n5_gaussianity", 5, "gaussianity", [0, 1, 2])]:
        for s in seeds:
            t0 = time.time()
            r = replay_full_state(rho7, n_latent, reg, s)
            B["runs"].append({"cond": cond, "seed": s, **r})
            pf = dict(zip(fnames, r["per_factor_best_corr"]))
            print(f"  [{cond}] seed={s}: per-factor best|corr| {pf}  "
                  f"mcc={r['matched_mcc']} ({time.time()-t0:.0f}s)", flush=True)
    out["full_state_replay"] = B

    # verdicts
    def vel_excluded(run):   # velocities' best corr low while positions high
        pf = dict(zip(fnames, run["per_factor_best_corr"]))
        return (max(pf["shoulder_vel"], pf["wrist_vel"]) < 0.5
                and min(pf["wrist"], pf["shoulder_sin"], pf["shoulder_cos"]) > 0.6)
    def all_recovered(run):
        return min(run["per_factor_best_corr"]) > 0.6
    n2 = [r for r in B["runs"] if r["cond"] == "n2_whitening"]
    n5 = [r for r in B["runs"] if r["cond"] == "n5_gaussianity"]
    out["verdicts"] = {
        "B_a_velocities_excluded_under_whitening_n2":
            f"{sum(vel_excluded(r) for r in n2)}/{len(n2)} seeds",
        "B_b_all_factors_recovered_under_sigreg_n5":
            f"{sum(all_recovered(r) for r in n5)}/{len(n5)} seeds",
    }
    print("\n================ STEP 0.75 VERDICTS ================", flush=True)
    for k, v in out["verdicts"].items():
        print(f"  {k}: {v}", flush=True)
    with open(os.path.join(OUT_DIR, "modes_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
