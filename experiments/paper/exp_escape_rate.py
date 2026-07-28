"""
Experiment E (escape rate): P(He2 invasion) as a function of the danger margin.

The meeting request (2026-07-27): a quantitative statement of "how close may the
slowest factor sit to the boundary before the He2 spoiler becomes likely", to
replace the rejected step-cap heuristic with monitored full-length runs plus a
calibrated risk number.

Data: the v5/v6 whitening-arm escape records (results/synthetic_ou/
results_v5_dynamics.json, results_v6_fine.json): per (rho1, seed), the first
step at which He2 content crossed the invasion criterion, or None if censored at
the horizon. rho2 = 0.70 throughout, so margin g = rho1^2 - rho2 in [0.04, 0.20].
Records are deduplicated by (rho1, seed) keeping the longest horizon.

REVISION 2026-07-28 (Hermite-tower), a SCOPING caveat, not a new result. The
original fit treated risk as a smooth function of the margin g alone. Under the
tower analysis the number of OPEN RUNGS M(rho1) = floor(log rho2 / log rho1)
also grows across this sweep (2 -> 6), since a competitor He_m opens whenever
rho1^m > rho2. Stratified:
    M = 2 (rho1 <= 0.88):  4/10 escaped (40%), g in [0.040, 0.074]
    M = 3 (0.89 - 0.91):  23/25 (92%),        g in [0.092, 0.128]
    M >= 4 (0.915+):      15/15 (100%),       g in [0.137, 0.203]
The rate jump sits at the m = 3 opening (rho1 = rho2^(1/3) = 0.888), which is
suggestive, BUT g and M are near-collinear by construction here (both increase
with rho1), and the head-to-head AIC does NOT favour the rung-count model
(margin-only 531.9 vs rung-count 536.3). So the honest reading is: this sweep
CANNOT separate the two explanations, and the fitted curve must not be
extrapolated to a spectrum whose (g, M) pairing differs from this sweep's.
Separating them needs a designed sweep holding g fixed while M varies (feasible
by moving rho2 with rho1); that is listed as future work, not claimed here.
The conclusion that survives either reading: at the SMALLEST measured margin,
where only M = 2 rungs are open, risk is already 40%, so the cliff stands.

Model. Escape times cluster hard at the first detection grid point (2000 steps)
at every margin, with a long tail behind them: a single exponential cannot
produce that shape. Two-channel model, both channels with a natural reading:
  - immediate commitment: with probability p(g) the init already lies in the
    He2 basin and invasion is effectively instantaneous (observed in (0, 2000]);
  - metastable crossing: otherwise a noise-driven barrier crossing with
    exponential waiting time, rate lam(g).
  P(escape <= t) = p + (1 - p) * (1 - exp(-lam * t))
Both parameters are logistic/log-linear in g:
  logit p(g) = a0 + a1 * g,     log lam(g) = b0 + b1 * g
Likelihood: escapes recorded at 2000 are interval-censored on (0, 2000]; later
escapes contribute the density at their recorded step; None contributes survival
at the horizon. Fit by MLE (scipy), errors by nonparametric bootstrap over runs.

Outputs: results/paper/escape_rate/{escape_fit.json, fig_escape_rate.png/pdf}
and the numbers quoted in theory/2026-07-28_he2-invasion-rate.md.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT_DIR = os.path.join(ROOT, "results", "paper", "escape_rate")
os.makedirs(OUT_DIR, exist_ok=True)

RHO2 = 0.70
GRID = 2000.0            # detection resolution of the escape monitor
DEFAULT_T = {"v5": 30000, "v6": 60000}


def n_open_rungs(rho1, rho2=RHO2):
    """M(rho1) = number of open Hermite rungs (m with rho1^m > rho2)."""
    if rho1 ** 2 <= rho2:
        return 0
    return int(np.floor(np.log(rho2) / np.log(rho1)))


def load_runs():
    runs = {}
    for tag, fn in [("v5", "results_v5_dynamics.json"), ("v6", "results_v6_fine.json")]:
        for r in json.load(open(os.path.join(ROOT, "results", "synthetic_ou", fn))):
            T = r.get("n_steps", DEFAULT_T[tag])
            key = (round(r["rho1"], 4), r["seed"])
            rec = dict(g=r["rho1"] ** 2 - RHO2, esc=r["escape_step"], T=T,
                       rho1=r["rho1"], M=n_open_rungs(r["rho1"]))
            if key not in runs or T > runs[key]["T"]:
                runs[key] = rec
    return list(runs.values())


def nll(theta, runs, covariate="g"):
    """covariate: 'g' (margin only, original) or 'M' (open-rung count)."""
    a0, a1, b0, b1 = theta
    total = 0.0
    for r in runs:
        g = r[covariate] if covariate == "g" else (r["M"] - 2) / 4.0
        p = 1.0 / (1.0 + np.exp(-(a0 + a1 * g)))
        lam = np.exp(b0 + b1 * g)
        if r["esc"] is None:                                # survived to horizon
            s = (1 - p) * np.exp(-lam * r["T"])
            total -= np.log(max(s, 1e-300))
        elif r["esc"] <= GRID:                              # interval (0, GRID]
            f = p + (1 - p) * (1 - np.exp(-lam * GRID))
            total -= np.log(max(f, 1e-300))
        else:                                               # density at t
            f = (1 - p) * lam * np.exp(-lam * r["esc"])
            total -= np.log(max(f, 1e-300))
    return total


def fit(runs, x0=(-2.0, 10.0, -12.0, 20.0), covariate="g"):
    best = None
    for scale in [1.0, 0.3, 3.0]:
        res = minimize(nll, np.array(x0) * scale, args=(runs, covariate),
                       method="Nelder-Mead",
                       options=dict(maxiter=8000, xatol=1e-6, fatol=1e-8))
        if best is None or res.fun < best.fun:
            best = res
    return best


def p_escape(theta, g, t):
    a0, a1, b0, b1 = theta
    p = 1.0 / (1.0 + np.exp(-(a0 + a1 * g)))
    lam = np.exp(b0 + b1 * g)
    return p + (1 - p) * (1 - np.exp(-lam * t))


def main():
    runs = load_runs()
    print(f"{len(runs)} deduplicated runs, margins "
          f"{sorted({round(r['g'],3) for r in runs})}")
    res = fit(runs)
    theta = res.x
    print(f"MLE theta = {np.round(theta, 3).tolist()}  nll={res.fun:.2f}")

    # --- rung stratification: is the driver the margin or the channel count? ---
    from collections import defaultdict
    strata = defaultdict(list)
    for r in runs:
        strata[r["M"]].append(r)
    print("\n=== stratified by open rungs M (tower structure) ===")
    strat_tbl = {}
    for M in sorted(strata):
        rs = strata[M]
        esc = sum(x["esc"] is not None for x in rs)
        gs = [x["g"] for x in rs]
        strat_tbl[M] = dict(n=len(rs), escaped=esc, rate=esc / len(rs),
                            g_min=min(gs), g_max=max(gs))
        print(f"  M={M}: {esc}/{len(rs)} escaped ({esc/len(rs):.0%}), "
              f"g in [{min(gs):+.3f}, {max(gs):+.3f}]")
    res_M = fit(runs, covariate="M")
    aic_g, aic_M = 2 * 4 + 2 * res.fun, 2 * 4 + 2 * res_M.fun
    print(f"  AIC: margin-only {aic_g:.1f} vs rung-count {aic_M:.1f} "
          f"-> {'rung count' if aic_M < aic_g else 'margin'} fits better "
          f"(delta {abs(aic_g-aic_M):.1f}; g and M are near-collinear here, so "
          f"this sweep cannot separate them)")

    # bootstrap over runs
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(200):
        sample = [runs[i] for i in rng.integers(len(runs), size=len(runs))]
        try:
            boots.append(fit(sample, x0=theta).x)
        except Exception:
            continue
    boots = np.array(boots)

    # headline numbers: P(invasion) on a 30k-step budget at representative margins
    table = {}
    for g in [0.02, 0.05, 0.10, 0.15, 0.20]:
        for T in [12000, 30000, 60000]:
            pe = p_escape(theta, g, T)
            bs = [p_escape(b, g, T) for b in boots]
            lo, hi = np.percentile(bs, [5, 95])
            table[f"g={g}_T={T}"] = dict(p=float(pe), lo=float(lo), hi=float(hi))
    # inversion: largest margin with P(invasion, T=30k) <= 10%
    gs = np.linspace(0.0, 0.25, 2001)
    pe30 = np.array([p_escape(theta, g, 30000) for g in gs])
    g_star = float(gs[pe30 <= 0.10][-1]) if (pe30 <= 0.10).any() else 0.0

    out = dict(model="two-channel: logit p = a0+a1*g, log lam = b0+b1*g",
               rung_strata=strat_tbl,
               aic_margin_only=float(aic_g), aic_rung_count=float(aic_M),
               rung_note=("margin g and open-rung count M(rho1) are near-collinear "
                          "across this sweep; the rate jump coincides with the m=3 "
                          "opening at rho1=rho2^(1/3)=0.888, but AIC does not favour "
                          "the rung model, so the two are NOT separated. Do not "
                          "extrapolate the curve to a different (g, M) pairing."),
               theta=dict(a0=theta[0], a1=theta[1], b0=theta[2], b1=theta[3]),
               n_runs=len(runs), nll=float(res.fun),
               grid=GRID, rho2=RHO2, table=table,
               g_star_10pct_30k=g_star,
               boot_theta_sd=boots.std(0).tolist())
    json.dump(out, open(os.path.join(OUT_DIR, "escape_fit.json"), "w"), indent=1)

    # ── figure ──────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_ID, C_DI = "#4477AA", "#CC3311"
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))

    ax = axes[0]
    from collections import defaultdict
    by_g = defaultdict(list)
    for r in runs:
        by_g[round(r["g"], 4)].append(r)
    for T, c in [(30000, C_ID), (60000, C_DI)]:
        gg = np.linspace(0.02, 0.22, 200)
        ax.plot(gg, [p_escape(theta, g, T) for g in gg], color=c, lw=1.6,
                label=f"fit, $T$={T//1000}k")
        for b in boots[:60]:
            ax.plot(gg, [p_escape(b, g, T) for g in gg], color=c, lw=0.4, alpha=0.06)
    for g, rs in sorted(by_g.items()):
        frac = np.mean([r["esc"] is not None for r in rs])
        Tmed = np.median([r["T"] for r in rs])
        c = C_ID if Tmed <= 30000 else C_DI
        ax.scatter([g], [frac], s=28, color=c, zorder=5,
                   edgecolor="k", lw=0.4)
        ax.annotate(f"{sum(r['esc'] is not None for r in rs)}/{len(rs)}",
                    (g, frac), textcoords="offset points", xytext=(4, -9),
                    fontsize=6.5)
    ax.axhline(0.10, color="gray", ls=":", lw=1)
    ax.axvline(g_star, color="gray", ls="--", lw=1)
    ax.text(g_star + 0.003, 0.03, f"$g^*_{{10\\%}}$={g_star:.3f}", fontsize=7.5,
            color="gray")
    ax.set_xlabel(r"danger margin  $g=\rho_1^2-\rho_2$")
    ax.set_ylabel(r"P(He$_2$ invasion by $T$)")
    ax.set_title("whitening arm, observed fractions + two-channel MLE", fontsize=9)
    ax.legend(fontsize=7.5, loc="center right")
    ax.grid(alpha=0.25, lw=0.5)

    # right panel: survival view, P(invasion) vs training budget per margin band.
    # NOTE the two channels are not separately identified at large g (a fast
    # metastable rate mimics the immediate channel); only the combined CDF is
    # quoted anywhere. Kaplan-Meier steps overlay the fitted curves.
    ax = axes[1]
    import matplotlib.cm as cm
    bands = [0.0396, 0.0744, 0.1010, 0.1464, 0.2025]
    colors = cm.viridis(np.linspace(0.05, 0.85, len(bands)))
    tt = np.linspace(500, 200000, 400)
    for g_band, c in zip(bands, colors):
        rs = [r for r in runs if abs(r["g"] - g_band) < 0.006]
        if not rs:
            continue
        ax.plot(tt, [p_escape(theta, g_band, t) for t in tt], color=c, lw=1.5,
                label=f"$g$={g_band:.2f} ({len(rs)} runs)")
        # Kaplan-Meier with right censoring; grid escapes count as events at GRID
        events = sorted([(r["esc"], 1) if r["esc"] is not None else (r["T"], 0)
                         for r in rs])
        at_risk, surv, xs, ys = len(rs), 1.0, [500], [0.0]
        for t_i, is_event in events:
            if is_event:
                xs += [t_i, t_i]
                ys += [1 - surv, None]
                surv *= (at_risk - 1) / at_risk
                ys[-1] = 1 - surv
            at_risk -= 1
        xs.append(max(r["T"] for r in rs)); ys.append(1 - surv)
        ax.plot(xs, ys, color=c, lw=1.0, ls="--", drawstyle="steps-post", alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("training steps $T$")
    ax.set_ylabel(r"P(He$_2$ invasion by $T$)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("risk vs budget (solid fit, dashed Kaplan-Meier)", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.grid(alpha=0.25, lw=0.5, which="both")

    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(OUT_DIR, f"fig_escape_rate.{ext}"), dpi=200)

    print(json.dumps(table, indent=1)[:800])
    print(f"g*_10% (T=30k) = {g_star:.3f}  "
          f"(rho1* = {np.sqrt(RHO2 + g_star):.3f} at rho2=0.70)")
    print(f"figure -> {OUT_DIR}/fig_escape_rate.png")


if __name__ == "__main__":
    main()
