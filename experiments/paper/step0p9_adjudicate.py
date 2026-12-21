"""
Step 0.9: adjudication round (third-review fixes). Four parts, all preregistered.

Part 1  Haar rotation-null anchors: MC estimate of Hungarian-MCC under random Q ~ O(n),
        n = 2..5. (Verify reviewer's O(3)=0.828+-0.080, O(5)=0.729+-0.060; O(2) analytic
        2*sqrt(2)/pi = 0.9003.)

Part 2  delta=56 safe-regime adjudication for the reacher position triple:
        NONPARAMETRIC margin(delta) = rho_shoulder_cos(delta) - rho_He2(wrist)(delta),
        episode-bootstrap CI (B=200).  Preregistered rule:
          CI_lo > 0 at delta=56  -> "safe" label stands (and OU extrapolation shown
                                     conservative: real squared series decays faster
                                     than the rho^2 law);
          else                   -> relabel "operationally stable boundary regime";
                                     pixel runs must carry an He2-content monitor and a
                                     step cap inside the escape-time margin.

Part 3  Cheetah position-quadruple {rootz, rooty, bthigh, fthigh} second-win probe:
        square-mode check done RIGHT this time (2*lam_min vs lam_max, nonparametric
        He2(rootz) margin at the working stride), then id-vs-diag replay x5 seeds at the
        EMPIRICAL rho(delta). Preregistered: diagonal beats identity in mean and
        variance; {bthigh, fthigh} evaluated as a subspace (near-tie 1.047); identity
        expected near the O(4) Haar null.

Part 4  Basket-mechanism regression diagnosis: train n=5 gaussianity(lam_kurt=3) 45k
        (the eviction case), find the latent coordinate NOT explained by the 5 factors,
        regress it on the harmonic dictionary (5x He2 + 10x He11).  Preregistered
        confirmation: R2_harm - R2_lin >= 0.3 AND |excess kurtosis| <= 1.

Outputs -> results/paper/step0p9/adjudication.json
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step0_spectrum import ENVS, collect, pooled  # noqa: E402
from step0p75_modes import build_mode_curves      # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "experiments/synthetic_ou"))

OUT_DIR = str(REPO_ROOT / "results/paper/step0p9")
os.makedirs(OUT_DIR, exist_ok=True)
out = {}


# ------------------------------------------------------------------ Part 1
def haar_null(n, draws=20000, rng=None):
    from scipy.stats import ortho_group
    from scipy.optimize import linear_sum_assignment
    vals = np.empty(draws)
    for t in range(draws):
        Q = np.abs(ortho_group.rvs(n, random_state=rng))
        ri, ci = linear_sum_assignment(-Q)
        vals[t] = Q[ri, ci].mean()
    return float(vals.mean()), float(vals.std())


print("=== Part 1: Haar rotation-null anchors ===", flush=True)
rng = np.random.default_rng(0)
nulls = {}
for n in (2, 3, 4, 5):
    m, s = haar_null(n, rng=rng)
    nulls[f"O({n})"] = [round(m, 3), round(s, 3)]
    print(f"  O({n}) Hungarian-MCC null = {m:.3f} +- {s:.3f}", flush=True)
print(f"  (analytic O(2) = 2*sqrt(2)/pi = {2*np.sqrt(2)/np.pi:.4f})", flush=True)
out["haar_nulls"] = nulls


# ------------------------------------------------------------------ Part 2
print("\n=== Part 2: delta=56 adjudication (reacher position triple) ===", flush=True)
rng2 = np.random.default_rng(0)
domain, task, extract = ENVS["reacher"]
episodes, names = collect(domain, task, extract, 30, 1000, rng2)
mode_names, curves = build_mode_curves(episodes, names, 200)   # (E, M, 200)
i_cos = mode_names.index("shoulder_cos")
i_he2w = mode_names.index("He2(wrist)")
i_sin = mode_names.index("shoulder_sin")
i_wrist = mode_names.index("wrist")

def margin_ci(curves, i_a, i_b, delta, B=200, rng=None):
    """margin = rho_a(delta) - rho_b(delta), episode bootstrap."""
    E = curves.shape[0]
    point = float(np.nanmean(curves[:, i_a, delta - 1])
                  - np.nanmean(curves[:, i_b, delta - 1]))
    bs = []
    for _ in range(B):
        idx = rng.integers(0, E, size=E)
        bs.append(np.nanmean(curves[idx, i_a, delta - 1])
                  - np.nanmean(curves[idx, i_b, delta - 1]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, float(lo), float(hi)

adj = {}
for d in (7, 56):
    pt, lo, hi = margin_ci(curves, i_cos, i_he2w, d, rng=rng2)
    adj[f"delta={d}"] = {"margin_cos_minus_He2wrist": round(pt, 4),
                         "ci": [round(lo, 4), round(hi, 4)]}
    print(f"  delta={d}: margin(shoulder_cos - He2(wrist)) = {pt:+.4f}  "
          f"CI [{lo:+.4f}, {hi:+.4f}]", flush=True)
pool = pooled(curves)
for nm, idx in [("wrist", i_wrist), ("shoulder_sin", i_sin),
                ("shoulder_cos", i_cos), ("He2(wrist)", i_he2w)]:
    adj.setdefault("rho_at_56", {})[nm] = round(float(pool[idx][55]), 4)
safe = adj["delta=56"]["ci"][0] > 0
adj["verdict"] = ("SAFE label stands (nonparametric margin CI > 0 at delta=56; "
                  "OU rho^2 extrapolation is conservative here)") if safe else \
                 ("RELABEL: operationally stable boundary regime — pixel runs must "
                  "carry an He2-content monitor and a step cap inside the escape margin")
print(f"  VERDICT: {adj['verdict']}", flush=True)
out["reacher_triple_adjudication"] = adj


# ------------------------------------------------------------------ Part 3
print("\n=== Part 3: cheetah position-quadruple probe ===", flush=True)
rng3 = np.random.default_rng(0)
domain, task, extract = ENVS["cheetah"]
episodes_c, names_c = collect(domain, task, extract, 30, 1000, rng3)
mode_names_c, curves_c = build_mode_curves(episodes_c, names_c, 200)
QUAD = ["rootz", "rooty", "bthigh", "fthigh"]
pool_c = pooled(curves_c)
DELTA_C = 11
rho_q = [float(pool_c[mode_names_c.index(f)][DELTA_C - 1]) for f in QUAD]
print(f"  empirical rho(delta={DELTA_C}) for {QUAD} = {[round(r,3) for r in rho_q]}",
      flush=True)
# square-mode check, done right: He2(rootz) vs fthigh margin, nonparametric with CI
i_fth = mode_names_c.index("fthigh")
i_he2r = mode_names_c.index("He2(rootz)")
ptq, loq, hiq = margin_ci(curves_c, i_fth, i_he2r, DELTA_C, rng=rng3)
print(f"  square-mode margin (fthigh - He2(rootz)) at delta={DELTA_C}: "
      f"{ptq:+.4f} CI [{loq:+.4f}, {hiq:+.4f}]", flush=True)

def replay(rho_vec, pred_type, seed, steps=12000, hidden=64):
    import torch, torch.nn as nn
    from data import MixingFunction
    from losses import whitening_loss
    from scipy.optimize import linear_sum_assignment
    n = len(rho_vec)
    rho = torch.tensor(rho_vec, dtype=torch.float32)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = MixingFunction(n, 5 * n, seed=0)
    import numpy as _np
    torch.manual_seed(seed); _np.random.seed(seed)
    enc = nn.Sequential(nn.Linear(5 * n, hidden), nn.LeakyReLU(0.2),
                        nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
                        nn.Linear(hidden, n))
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    for _ in range(steps):
        z = torch.randn(512, n)
        zp = rho * z + noise * torch.randn(512, n)
        with torch.no_grad():
            x, xp = mixing(z), mixing(zp)
        y, yp = enc(x), enc(xp)
        if pred_type == "diagonal":
            w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pr = w * y
        else:
            pr = y
        loss = whitening_loss(pr, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(20000, n)
        h = enc(mixing(z_ev)).numpy(); zn = z_ev.numpy()
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C[i, j] = abs(np.corrcoef(h[:, i], zn[:, j])[0, 1])
    ri, ci = linear_sum_assignment(-C)
    # subspace-aware MCC (preregistered concession for the near-tie {bthigh, fthigh}):
    # rootz/rooty keep their Hungarian-matched values (distinctness enforced);
    # bthigh/fthigh contribute their best single-coordinate |corr| (subspace recovery,
    # internal ordering not required).
    matched = {int(c): float(C[r, c]) for r, c in zip(ri, ci)}
    parts = [matched.get(0, 0.0), matched.get(1, 0.0),
             float(C[:, 2].max()), float(C[:, 3].max())]
    return {"per_factor_best": [round(v, 3) for v in C.max(0)],
            "mcc": round(float(C[ri, ci].mean()), 3),
            "mcc_subspace_aware": round(float(np.mean(parts)), 3)}

runs = []
for pt in ("identity", "diagonal"):
    for s in range(5):
        t0 = time.time()
        r = replay(rho_q, pt, s)
        runs.append({"pred": pt, "seed": s, **r})
        print(f"  [{pt}] seed={s}: {dict(zip(QUAD, r['per_factor_best']))} "
              f"mcc={r['mcc']} ({time.time()-t0:.0f}s)", flush=True)
mid = [r["mcc"] for r in runs if r["pred"] == "identity"]
mdg = [r["mcc"] for r in runs if r["pred"] == "diagonal"]
print(f"  identity MCC {np.mean(mid):.3f}+-{np.std(mid):.3f}  (O(4) null "
      f"{nulls['O(4)'][0]}+-{nulls['O(4)'][1]})", flush=True)
print(f"  diagonal MCC {np.mean(mdg):.3f}+-{np.std(mdg):.3f}", flush=True)
out["cheetah_quadruple"] = {
    "delta": DELTA_C, "rho_empirical": [round(r, 3) for r in rho_q],
    "square_margin_ci": [round(ptq, 4), round(loq, 4), round(hiq, 4)],
    "runs": runs,
    "identity": [round(float(np.mean(mid)), 3), round(float(np.std(mid)), 3)],
    "diagonal": [round(float(np.mean(mdg)), 3), round(float(np.std(mdg)), 3)],
}


# ------------------------------------------------------------------ Part 4
print("\n=== Part 4: basket-mechanism regression diagnosis ===", flush=True)
import torch, torch.nn as nn                                    # noqa: E402
from data import MixingFunction                                 # noqa: E402
from losses import gaussianity_loss                             # noqa: E402
LAM = {"wrist": 0.011886, "shoulder_sin": 0.023605, "shoulder_cos": 0.025939,
       "shoulder_vel": 0.068935, "wrist_vel": 0.100093}
FN = list(LAM)
RHO7 = [float(np.exp(-7 * LAM[k])) for k in FN]
rho = torch.tensor(RHO7, dtype=torch.float32); noise = torch.sqrt(1 - rho ** 2)
mixing = MixingFunction(5, 25, seed=0)
torch.manual_seed(0); np.random.seed(0)
enc = nn.Sequential(nn.Linear(25, 64), nn.LeakyReLU(0.2),
                    nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 5))
opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
t0 = time.time()
for _ in range(45000):
    z = torch.randn(512, 5); zp = rho * z + noise * torch.randn(512, 5)
    with torch.no_grad():
        x, xp = mixing(z), mixing(zp)
    y, yp = enc(x), enc(xp)
    w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
    loss = gaussianity_loss(w * y, yp, y, lam_kurt=3.0)
    opt.zero_grad(); loss.backward(); opt.step()
enc.eval()
with torch.no_grad():
    z_ev = torch.randn(40000, 5)
    h = enc(mixing(z_ev)).numpy(); zn = z_ev.numpy()
print(f"  trained eviction case in {time.time()-t0:.0f}s", flush=True)

def ols_r2(X, y):
    X1 = np.column_stack([X, np.ones(len(X))])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    return 1 - resid.var() / y.var(), beta[:-1]

# suspect = latent coordinate least explained by the 5 linear factors
lin_r2 = [ols_r2(zn, h[:, i])[0] for i in range(5)]
suspect = int(np.argmin(lin_r2))
dict_cols, dict_names = [], []
for i in range(5):
    dict_cols.append((zn[:, i] ** 2 - 1) / np.sqrt(2)); dict_names.append(f"He2({FN[i]})")
for i in range(5):
    for j in range(i + 1, 5):
        dict_cols.append(zn[:, i] * zn[:, j]); dict_names.append(f"He11({FN[i]},{FN[j]})")
H = np.column_stack(dict_cols)
r2_lin = lin_r2[suspect]
r2_full, beta = ols_r2(np.column_stack([zn, H]), h[:, suspect])
hs = (h[:, suspect] - h[:, suspect].mean()) / h[:, suspect].std()
kurt = float((hs ** 4).mean())
load = sorted(zip(dict_names, np.abs(beta[5:])), key=lambda t: -t[1])[:5]
confirmed = (r2_full - r2_lin >= 0.3) and abs(kurt - 3) <= 1.0
out["basket_diagnosis"] = {
    "per_coord_linear_R2": [round(v, 3) for v in lin_r2],
    "suspect_coord": suspect,
    "R2_linear": round(float(r2_lin), 3),
    "R2_linear_plus_harmonics": round(float(r2_full), 3),
    "harmonic_increment": round(float(r2_full - r2_lin), 3),
    "kurtosis": round(kurt, 3),
    "top_harmonic_loadings": [[n_, round(float(v), 3)] for n_, v in load],
    "preregistered_confirmed": bool(confirmed),
}
print(f"  per-coord linear R2: {[round(v,3) for v in lin_r2]}  -> suspect coord {suspect}",
      flush=True)
print(f"  suspect: R2_lin={r2_lin:.3f} -> +harmonics {r2_full:.3f} "
      f"(increment {r2_full-r2_lin:+.3f}); kurtosis={kurt:.2f}", flush=True)
print(f"  top harmonic loadings: {load}", flush=True)
print(f"  BASKET MECHANISM {'CONFIRMED' if confirmed else 'NOT confirmed'} "
      f"(rule: increment>=0.3 & |kurt-3|<=1)", flush=True)

with open(os.path.join(OUT_DIR, "adjudication.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved -> {OUT_DIR}/adjudication.json", flush=True)
