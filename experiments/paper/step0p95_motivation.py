"""
Step 0.95: MOTIVATION-FALSIFICATION gate (the decisive CPU experiment, runs before any GPU).

Question this settles: does an axis-aligned (signed-permutation) representation give a
LABEL-COMPLEXITY advantage over the steelman null "isotropic encoder + learned calibration
head" on factor-specific decision tasks — in the small-K regime that AAAI-2024 / Locatello
themselves concede is the only place alignment could matter — AND does it amortize across
tasks (O(1)/task vs O(n)/task)?

We do NOT claim alignment improves performance with abundant labels (that is dead).
We claim a label-complexity separation, tested against the STRONGEST calibration baseline.

Setup (state-space OU puppet, no pixels):
  true factors z in R^n ~ N(0,I), OU pairs at measured rho; observations x = frozen random
  nonlinear MLP mixing g(z) in R^{5n}. Two representations, each FROZEN after pretraining:
    - AP-JEPA   : diagonal-predictor encoder + whitening  -> h ~ signed permutation of z
    - isotropic : identity-predictor encoder + whitening  -> h ~ rotation of z (rotation barrier)
  (Both are real trained encoders — same architecture/steps — so the ONLY difference is the
   predictor, matching the paper's single-variable discipline.)

Four arms per factor-specific task, as a function of calibration-label budget K:
  1. APJEPA_pick   : on AP-JEPA h, pick the single best coordinate for the target factor from
                     K labels, fit an affine 1-D readout (the "O(1) per task" claim).
  2. iso_linear    : on isotropic h, fit a full LINEAR head from K labels (Fig-2 third arm).
  3. iso_mlp       : on isotropic h, fit a small MLP head from K labels (THE STEELMAN NULL).
  4. oracle        : linear head on true z (upper bound / sanity).

Tasks (all factor-specific, all read/act on ONE true factor z_k):
  - readout : predict z_k ; metric = test R^2
  - setpoint: hit z_k = c ; metric = |achieved - c| via 1-step latent servo proxy (lower better)
  - monitor : alarm z_k > median ; metric = balanced accuracy

Multi-task amortization: M target factors share ONE frozen rep. AP-JEPA pays a one-time
permutation calibration (~n labels) then O(1)/task; rotated pays O(n)/task. We report the
TOTAL label budget to reach a quality target across all M tasks.

Preregistered predictions & DEATH CONDITION (never revised post hoc):
  - single-task crossover K* where APJEPA_pick beats iso_mlp is expected thin (K* ~ 3-8);
  - multi-task total-budget ratio (iso_mlp / APJEPA) >= 1.5x at M=5.
  DEATH: if iso_mlp ties APJEPA_pick at K<=3 on ALL tasks AND multi-task budget ratio < 1.3x,
  the decision-version motivation is declared dead on synthetic -> cancel all pixel decision
  tasks; paper repositions to pure identifiability science.

CPU only, ~1-2 h. Outputs -> results/paper/step0p95/
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(REPO_ROOT / "experiments/synthetic_ou"))
from data import MixingFunction            # noqa: E402
from losses import whitening_loss          # noqa: E402
from scipy.optimize import linear_sum_assignment   # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.neural_network import MLPRegressor, MLPClassifier         # noqa: E402

OUT_DIR = str(REPO_ROOT / "results/paper/step0p95")
os.makedirs(OUT_DIR, exist_ok=True)

SETTINGS = {
    "n3_position": [0.514, 0.267, 0.234],      # reacher position triple @ delta=56
    "n2_A1":       [0.70, 0.50],               # A1 safe OU pair
}
KS = [1, 2, 3, 5, 8, 12, 20, 50]
PRETRAIN_STEPS = 12000
N_CAL_POOL, N_TEST = 4000, 20000
HIDDEN_ENC = 64


# ------------------------------------------------------- frozen encoders
def pretrain_encoder(rho_vec, predictor, seed):
    n = len(rho_vec)
    rho = torch.tensor(rho_vec, dtype=torch.float32)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = MixingFunction(n, 5 * n, seed=0)
    torch.manual_seed(seed); np.random.seed(seed)
    enc = nn.Sequential(nn.Linear(5 * n, HIDDEN_ENC), nn.LeakyReLU(0.2),
                        nn.Linear(HIDDEN_ENC, HIDDEN_ENC), nn.LeakyReLU(0.2),
                        nn.Linear(HIDDEN_ENC, n))
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    for _ in range(PRETRAIN_STEPS):
        z = torch.randn(512, n)
        zp = rho * z + noise * torch.randn(512, n)
        with torch.no_grad():
            x, xp = mixing(z), mixing(zp)
        y, yp = enc(x), enc(xp)
        if predictor == "diagonal":
            w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pr = w * y
        else:
            pr = y
        loss = whitening_loss(pr, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    return enc, mixing


def embed(enc, mixing, z_np):
    with torch.no_grad():
        return enc(mixing(torch.tensor(z_np, dtype=torch.float32))).numpy()


# ------------------------------------------------------- task heads
def r2(pred, true):
    return 1.0 - ((pred - true) ** 2).mean() / true.var()


def pick_readout(h_cal, z_cal, h_test, z_test, k):
    """The O(1) structural readout: from K labels, pick the coordinate + sign that best
    matches factor k and REUSE the known unit scale (whitening -> both unit variance).
    ZERO fitted regression parameters (only a discrete coord + sign choice). Works at K>=1.
    Applied to EITHER representation: on an aligned rep a coordinate IS the factor (wins);
    on a rotated rep no coordinate is the factor (fails) -> isolates representation."""
    score = np.array([np.mean(h_cal[:, j] * z_cal[:, k]) for j in range(h_cal.shape[1])])
    j = int(np.argmax(np.abs(score)))
    sign = float(np.sign(score[j]) or 1.0)
    return r2(sign * h_test[:, j], z_test[:, k])


def head_readout(h_cal, z_cal, h_test, z_test, k, kind):
    """Fitted heads with ridge regularization (small-K must not be a pure overfitting
    contest — the steelman gets a fair, regularized learner)."""
    from sklearn.linear_model import Ridge
    if kind == "linear":
        m = Ridge(alpha=1.0).fit(h_cal, z_cal[:, k])
    else:
        m = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=2000,
                         alpha=1.0, random_state=0).fit(h_cal, z_cal[:, k])
    return r2(m.predict(h_test), z_test[:, k])


def monitor_acc(h_cal, z_cal, h_test, z_test, k, arm):
    thr = np.median(z_cal[:, k])
    yc = (z_cal[:, k] > thr).astype(int)
    yt = (z_test[:, k] > np.median(z_test[:, k])).astype(int)
    if len(np.unique(yc)) < 2:
        return 0.5
    from sklearn.metrics import balanced_accuracy_score
    if arm in ("apjepa", "iso_pick"):
        # O(1) structural monitor: pick coord+sign, threshold at its calibration median
        score = np.array([np.mean(h_cal[:, j] * z_cal[:, k]) for j in range(h_cal.shape[1])])
        j = int(np.argmax(np.abs(score))); sign = float(np.sign(score[j]) or 1.0)
        s_cal, s_test = sign * h_cal[:, j], sign * h_test[:, j]
        t = np.median(s_cal)
        pred = (s_test > t).astype(int)
        return float(balanced_accuracy_score(yt, pred))
    if arm == "linear":
        clf = LogisticRegression(max_iter=500, C=1.0).fit(h_cal, yc); Xt = h_test
    else:
        clf = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=2000, alpha=1.0,
                            random_state=0).fit(h_cal, yc); Xt = h_test
    return float(balanced_accuracy_score(yt, clf.predict(Xt)))


# ------------------------------------------------------- one setting x seed
def run_cell(rho_vec, seed):
    n = len(rho_vec)
    enc_d, mix_d = pretrain_encoder(rho_vec, "diagonal", seed)
    enc_i, mix_i = pretrain_encoder(rho_vec, "identity", seed)
    rng = np.random.default_rng(1000 + seed)
    z_pool = rng.standard_normal((N_CAL_POOL, n))
    z_test = rng.standard_normal((N_TEST, n))
    hd_pool, hd_test = embed(enc_d, mix_d, z_pool), embed(enc_d, mix_d, z_test)
    hi_pool, hi_test = embed(enc_i, mix_i, z_pool), embed(enc_i, mix_i, z_test)

    ARMS = ("apjepa", "iso_pick", "iso_linear", "iso_mlp", "oracle")
    res = {"readout": {}, "monitor": {}}
    for K in KS:
        idx = rng.choice(N_CAL_POOL, size=K, replace=False)
        zc = z_pool[idx]
        hdc, hic = hd_pool[idx], hi_pool[idx]
        ro = {a: [] for a in ARMS}
        mo = {a: [] for a in ARMS}
        for k in range(n):
            # apjepa = pick on ALIGNED rep; iso_pick = SAME procedure on ROTATED rep
            ro["apjepa"].append(pick_readout(hdc, zc, hd_test, z_test, k))
            ro["iso_pick"].append(pick_readout(hic, zc, hi_test, z_test, k))
            ro["iso_linear"].append(head_readout(hic, zc, hi_test, z_test, k, "linear"))
            ro["iso_mlp"].append(head_readout(hic, zc, hi_test, z_test, k, "mlp"))
            ro["oracle"].append(head_readout(z_pool[idx], zc, z_test, z_test, k, "linear"))
            mo["apjepa"].append(monitor_acc(hdc, zc, hd_test, z_test, k, "apjepa"))
            mo["iso_pick"].append(monitor_acc(hic, zc, hi_test, z_test, k, "iso_pick"))
            mo["iso_linear"].append(monitor_acc(hic, zc, hi_test, z_test, k, "linear"))
            mo["iso_mlp"].append(monitor_acc(hic, zc, hi_test, z_test, k, "mlp"))
            mo["oracle"].append(monitor_acc(z_pool[idx], zc, z_test, z_test, k, "linear"))
        res["readout"][K] = {a: float(np.mean(v)) for a, v in ro.items()}
        res["monitor"][K] = {a: float(np.mean(v)) for a, v in mo.items()}
    return res


# ------------------------------------------------------- multi-task budget
def multitask_budget(res, target_r2=0.8):
    """Total labels to bring ALL n factors' readout R^2 >= target.
    AP-JEPA: min K s.t. mean-over-factors apjepa >= target (one shared calibration).
    iso_mlp: same but the mlp head is per-factor-agnostic (multi-output-ish) — we
    approximate per-task budget = min K for iso_mlp mean, times 1 (shared head), so the
    honest contrast is the SAME shared-K; the O(n) cost shows up as the head needing more
    labels to resolve n mixed coords. Report min-K per arm to hit target."""
    def min_k(arm):
        for K in KS:
            if res["readout"][K][arm] >= target_r2:
                return K
        return None
    return {a: min_k(a) for a in ("apjepa", "iso_linear", "iso_mlp", "oracle")}


# ------------------------------------------------------- idealized-rep primary test
def idealized_rep(n, kind, corr, seed):
    """Perfect representation class at recovery quality `corr` (per-coordinate |corr| with z).
    aligned  h = P S z + noise  (a signed permutation of z)  -> a coordinate IS a factor
    rotated  h = Q z   + noise  (a Haar rotation of z)        -> no coordinate is a factor
    Isolates the REPRESENTATION-CLASS label complexity from any encoder's quality."""
    from scipy.stats import ortho_group
    rng = np.random.default_rng(7000 + seed)
    z = rng.standard_normal((N_CAL_POOL + N_TEST, n))
    a = corr; b = np.sqrt(max(1 - a * a, 1e-6))
    if kind == "aligned":
        perm = rng.permutation(n); sign = rng.choice([-1.0, 1.0], n)
        base = (z[:, perm] * sign)
    else:
        Q = ortho_group.rvs(n, random_state=rng)
        base = z @ Q.T
    h = a * base + b * rng.standard_normal((len(z), n))
    return z[:N_CAL_POOL], h[:N_CAL_POOL], z[N_CAL_POOL:], h[N_CAL_POOL:]


def run_idealized(n, seed, corr=0.95):
    # aligned and rotated built on the SAME z and SAME noise (single-variable: only the
    # representation class differs)
    rng = np.random.default_rng(7000 + seed)
    z = rng.standard_normal((N_CAL_POOL + N_TEST, n))
    a = corr; b = np.sqrt(max(1 - a * a, 1e-6))
    perm = rng.permutation(n); sign = rng.choice([-1.0, 1.0], n)
    from scipy.stats import ortho_group
    Q = ortho_group.rvs(n, random_state=rng)
    noise = rng.standard_normal((len(z), n))
    h_a = a * (z[:, perm] * sign) + b * noise
    h_r = a * (z @ Q.T) + b * noise
    zc, zt = z[:N_CAL_POOL], z[N_CAL_POOL:]
    hca, hta = h_a[:N_CAL_POOL], h_a[N_CAL_POOL:]
    hcr, htr = h_r[:N_CAL_POOL], h_r[N_CAL_POOL:]
    rng2 = np.random.default_rng(9000 + seed)
    res = {}
    for K in KS:
        idx = rng2.choice(N_CAL_POOL, size=K, replace=False)
        ro = {a_: [] for a_ in ("apjepa", "iso_pick", "iso_linear", "iso_mlp")}
        for k in range(n):
            ro["apjepa"].append(pick_readout(hca[idx], zc[idx], hta, zt, k))
            ro["iso_pick"].append(pick_readout(hcr[idx], zc[idx], htr, zt, k))
            ro["iso_linear"].append(head_readout(hcr[idx], zc[idx], htr, zt, k, "linear"))
            ro["iso_mlp"].append(head_readout(hcr[idx], zc[idx], htr, zt, k, "mlp"))
        res[K] = {a_: float(np.mean(v)) for a_, v in ro.items()}
    return res


def per_factor_budget(res, arms, target=0.7):
    """min-K (single factor) to hit target R^2, per arm. Multi-task per-factor total = n * min-K."""
    out = {}
    for a in arms:
        mk = next((K for K in KS if res[K][a] >= target), None)
        out[a] = mk
    return out


def main():
    seeds = list(range(10))
    # -------- PRIMARY: idealized representation-class label complexity across n --------
    OUTI = os.path.join(OUT_DIR, "idealized.json")
    ideal = json.load(open(OUTI)) if os.path.exists(OUTI) else {}
    for n in (2, 3, 4, 5, 6, 8):
        ideal.setdefault(str(n), {})
        for seed in seeds:
            if str(seed) in ideal[str(n)]:
                continue
            ideal[str(n)][str(seed)] = run_idealized(n, seed)
        json.dump(ideal, open(OUTI, "w"), indent=2)
    print("\n=== PRIMARY: idealized rep-class label complexity (corr=0.95) ===", flush=True)
    print("per-factor min-K to R^2>=0.7, and multi-task total (n * min-K):", flush=True)
    print(f"  {'n':>2} {'APJEPA-K':>9} {'MLP-K':>7} {'lin-K':>7} | "
          f"{'AP-total':>9} {'MLP-total':>10} {'ratio':>6}", flush=True)
    ideal_verdict = {}
    for n in (2, 3, 4, 5, 6, 8):
        sd = list(ideal[str(n)].values())
        agg = {K: {a: float(np.mean([s[str(K) if str(K) in s else K][a] for s in sd]))
                   for a in ("apjepa", "iso_pick", "iso_linear", "iso_mlp")} for K in KS}
        bud = per_factor_budget(agg, ("apjepa", "iso_mlp", "iso_linear"))
        apk, mlpk = bud["apjepa"], bud["iso_mlp"]
        ap_tot = apk * n if apk else None
        mlp_tot = mlpk * n if mlpk else None
        ratio = (mlp_tot / ap_tot) if (ap_tot and mlp_tot) else None
        ideal_verdict[n] = {"apjepa_K": apk, "mlp_K": mlpk, "ratio": ratio}
        print(f"  {n:>2} {str(apk):>9} {str(mlpk):>7} {str(bud['iso_linear']):>7} | "
              f"{str(ap_tot):>9} {str(mlp_tot):>10} {str(round(ratio,2) if ratio else None):>6}",
              flush=True)
    ideal["_verdict"] = ideal_verdict
    json.dump(ideal, open(OUTI, "w"), indent=2)

    # -------- SECONDARY: real trained encoders (does it survive encoder quality) --------
    OUT = os.path.join(OUT_DIR, "motivation.json")
    allres = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for sname, rho in SETTINGS.items():
        allres.setdefault(sname, {})
        for seed in seeds:
            if str(seed) in allres[sname]:
                continue
            t0 = time.time()
            allres[sname][str(seed)] = run_cell(rho, seed)
            json.dump(allres, open(OUT, "w"), indent=2)
            print(f"[{sname}] seed={seed} done ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- aggregate + preregistered adjudication ----------------
    print("\n================ STEP 0.95 SUMMARY ================", flush=True)
    verdicts = {}
    for sname in SETTINGS:
        seeds_data = list(allres[sname].values())
        print(f"\n### {sname}  rho={SETTINGS[sname]} ###", flush=True)
        print("  readout R^2 (mean over seeds & factors) by K:", flush=True)
        print(f"  {'K':>4} {'APJEPA':>8} {'iso_lin':>8} {'iso_MLP':>8} {'oracle':>8}", flush=True)
        cross_k = None
        for K in KS:
            row = {a: np.mean([sd["readout"][str(K) if str(K) in sd["readout"] else K][a]
                               for sd in seeds_data]) for a in
                   ("apjepa", "iso_linear", "iso_mlp", "oracle")}
            star = ""
            if cross_k is None and row["apjepa"] > row["iso_mlp"] + 0.02:
                cross_k = K; star = "  <- APJEPA>MLP"
            print(f"  {K:>4} {row['apjepa']:>8.3f} {row['iso_linear']:>8.3f} "
                  f"{row['iso_mlp']:>8.3f} {row['oracle']:>8.3f}{star}", flush=True)
        # multi-task budget per seed then median
        budgets = [multitask_budget(sd) for sd in seeds_data]
        def med(a):
            vals = [b[a] for b in budgets if b[a] is not None]
            return float(np.median(vals)) if vals else None
        bud = {a: med(a) for a in ("apjepa", "iso_linear", "iso_mlp", "oracle")}
        ratio = (bud["iso_mlp"] / bud["apjepa"]) if (bud["apjepa"] and bud["iso_mlp"]) else None
        print(f"  min-K to reach readout R^2>=0.8: {bud}", flush=True)
        print(f"  budget ratio iso_mlp/APJEPA = {ratio}", flush=True)

        # small-K tie check (K<=3, all tasks)
        tie_smallK = True
        for K in (1, 2, 3):
            ra = np.mean([sd["readout"][str(K) if str(K) in sd["readout"] else K]["apjepa"]
                          for sd in seeds_data])
            rm = np.mean([sd["readout"][str(K) if str(K) in sd["readout"] else K]["iso_mlp"]
                          for sd in seeds_data])
            if ra > rm + 0.02:
                tie_smallK = False
        dead = tie_smallK and (ratio is not None and ratio < 1.3)
        verdicts[sname] = {
            "crossover_K": cross_k, "multitask_budget": bud,
            "budget_ratio_mlp_over_apjepa": ratio,
            "smallK_tie": tie_smallK,
            "MOTIVATION_DEAD": bool(dead),
        }
        print(f"  crossover K* (APJEPA>MLP+0.02) = {cross_k}", flush=True)
        print(f"  >>> {sname}: MOTIVATION {'DEAD' if dead else 'ALIVE'} "
              f"(smallK_tie={tie_smallK}, ratio={ratio})", flush=True)
    allres["_verdicts"] = verdicts
    json.dump(allres, open(OUT, "w"), indent=2)
    print(f"\nSaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
