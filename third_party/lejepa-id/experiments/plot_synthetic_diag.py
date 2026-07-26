"""Comparison plots for the synthetic identity-vs-diagonal predictor experiment.

Reads results/synthetic_diag/results.json (v1, fixed lamb) and, if present,
results_v2.json (lamb sweep -> best lamb per condition). Produces:
  Plot A: per-axis MCC (identity vs diagonal)  -- THE KEY, rotation-SENSITIVE plot
  Plot B: learned diagonal weights vs true rho
  Plot C: MCC vs anisotropy gap |rho1-rho2|
  Plot D: orthogonality error (identity vs diagonal)
plus per-dim R2 (rotation-invariant, for reference) and a summary CSV.
"""
import os, json, glob, csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RD = "results/synthetic_diag"
PLOTS = os.path.join(RD, "plots")
IDENT_C, DIAG_C = "#4C72B0", "#C44E52"


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def rho_key(r):
    return (round(float(r[0]), 2), round(float(r[1]), 2))


def pick_best(rows):
    """If rows have 'lamb', pick best lamb per (rho,pred) by mean MCC across seeds.
    Returns {(rho,pred): [rows at best lamb]}."""
    has_lamb = any("lamb" in r for r in rows)
    g = defaultdict(list)
    if not has_lamb:
        for r in rows:
            g[(rho_key(r["rho"]), r["predictor"])].append(r)
        return dict(g)
    bylam = defaultdict(lambda: defaultdict(list))
    for r in rows:
        bylam[(rho_key(r["rho"]), r["predictor"])][r["lamb"]].append(r)
    best = {}
    for key, lm in bylam.items():
        bl = max(lm, key=lambda L: np.mean([x["mcc"] for x in lm[L]]))
        best[key] = lm[bl]
    return best


def agg(rows, field):
    v = [r[field] for r in rows]
    return float(np.mean(v)), float(np.std(v))


def main():
    os.makedirs(PLOTS, exist_ok=True)
    v3 = load(os.path.join(RD, "results_v3.json"))
    v2 = load(os.path.join(RD, "results_v2.json"))
    v1 = load(os.path.join(RD, "results.json"))
    if v3:
        rows, tag = v3, "whitening-reg (v4 loss)"
    elif v2:
        rows, tag = v2, "v2(λ-swept)"
    else:
        rows, tag = v1, "v1(λ=0.01 SIGReg)"
    if not rows:
        print("no results"); return
    best = pick_best(rows)
    rhos = sorted({k[0] for k in best}, key=lambda t: -abs(t[0] - t[1]))
    labels = [f"ρ=[{r[0]:.2f},{r[1]:.2f}]\nΔρ={abs(r[0]-r[1]):.2f}" for r in rhos]

    def series(pred, field, dim=None):
        m, s = [], []
        for r in rhos:
            rl = best.get((r, pred))
            if not rl:
                m.append(np.nan); s.append(0); continue
            if dim is None:
                a, b = agg(rl, field)
            else:
                arr = np.array([row[field][dim] for row in rl])
                a, b = arr.mean(), arr.std()
            m.append(a); s.append(b)
        return np.array(m), np.array(s)

    x = np.arange(len(rhos)); w = 0.35

    # Plot A: MCC (rotation-sensitive) -- KEY
    fig, ax = plt.subplots(figsize=(8, 5))
    for pred, off, c in [("identity", -0.5, IDENT_C), ("diagonal", 0.5, DIAG_C)]:
        m, s = series(pred, "mcc")
        ax.bar(x + off * w, m, w, yerr=s, capsize=4, color=c, edgecolor="black",
               linewidth=0.5, label=pred)
        for i, v in enumerate(m):
            ax.text(x[i] + off * w, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1)
    ax.set_ylabel("per-axis MCC (Hungarian-matched |corr|)")
    ax.set_title(f"Plot A. Axis recovery (MCC): Identity vs Diagonal predictor  [{tag}]")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "A_mcc.png"), dpi=130); print("saved A_mcc.png")

    # Plot A2: per-dim R2 (rotation-invariant, reference)
    fig, ax = plt.subplots(figsize=(9, 5))
    ww = 0.18
    for pred, off, c in [("identity", -1.5, IDENT_C), ("diagonal", 0.5, DIAG_C)]:
        for dim in range(2):
            m, s = series(pred, "r2_per_dim", dim=dim)
            ax.bar(x + (off + dim) * ww, m, ww, yerr=s, capsize=3, color=c,
                   hatch=None if dim == 0 else "//", edgecolor="black", linewidth=0.5,
                   label=f"{pred} dim{dim}")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1)
    ax.set_ylabel("per-dim $R^2$ (full linear regr., rotation-invariant)")
    ax.set_title(f"Reference: per-dim R² (rotation-invariant)  [{tag}]")
    ax.legend(ncol=2, fontsize=9); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "A2_per_dim_r2.png"), dpi=130); print("saved A2_per_dim_r2.png")

    # Plot B: learned w vs true rho
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    xs, ys = [], []
    for r in rhos:
        rl = best.get((r, "diagonal")) or []
        for row in rl:
            wf = row.get("w_final")
            if not wf:
                continue
            for j in range(len(wf)):
                xs.append(r[j]); ys.append(abs(wf[j]))
    if xs:
        ax.scatter(xs, ys, alpha=0.7, color=DIAG_C, edgecolor="black", linewidth=0.4, s=60)
    ax.plot([0.3, 1.05], [0.3, 1.05], "k--", alpha=0.6, label="y = x")
    ax.set_xlim(0.3, 1.05); ax.set_ylim(0.3, 1.05)
    ax.set_xlabel("true $\\rho_j$"); ax.set_ylabel("learned $|w_j|$")
    ax.set_title(f"Plot B. Diagonal weights vs true ρ  [{tag}]")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "B_weights_vs_rho.png"), dpi=130); print("saved B_weights_vs_rho.png")

    # Plot C: MCC vs anisotropy gap
    fig, ax = plt.subplots(figsize=(7, 5))
    for pred, c in [("identity", IDENT_C), ("diagonal", DIAG_C)]:
        gaps = [abs(r[0] - r[1]) for r in rhos]
        m, s = series(pred, "mcc")
        order = np.argsort(gaps)
        ax.errorbar(np.array(gaps)[order], m[order], yerr=s[order], marker="o",
                    capsize=4, color=c, label=pred)
    ax.set_xlabel("anisotropy gap $|\\rho_1-\\rho_2|$"); ax.set_ylabel("per-axis MCC")
    ax.set_ylim(0, 1); ax.set_title(f"Plot C. MCC vs anisotropy gap  [{tag}]")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "C_mcc_vs_gap.png"), dpi=130); print("saved C_mcc_vs_gap.png")

    # Plot D: orth error
    fig, ax = plt.subplots(figsize=(8, 5))
    for pred, off, c in [("identity", -0.5, IDENT_C), ("diagonal", 0.5, DIAG_C)]:
        m, s = series(pred, "orth_error")
        ax.bar(x + off * w, m, w, yerr=s, capsize=4, color=c, edgecolor="black",
               linewidth=0.5, label=pred)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("orthogonality error (lower=better)")
    ax.set_title(f"Plot D. Orthogonality error  [{tag}]")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "D_orth_error.png"), dpi=130); print("saved D_orth_error.png")

    # CSV
    with open(os.path.join(RD, "summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["rho1", "rho2", "gap", "predictor", "best_lamb", "n", "mcc_mean", "mcc_std",
                     "r2_hz_mean", "r2_dim0", "r2_dim1", "orth_mean", "w_final_mean"])
        for (rho, pred), rl in sorted(best.items(), key=lambda kv: (-abs(kv[0][0][0]-kv[0][0][1]), kv[0][1])):
            mc, ms = agg(rl, "mcc"); rh, _ = agg(rl, "r2_hz"); om, _ = agg(rl, "orth_error")
            pd = np.array([r["r2_per_dim"] for r in rl]).mean(0)
            wfs = [r["w_final"] for r in rl if r.get("w_final")]
            wm = np.mean([np.sort(np.abs(x))[::-1] for x in wfs], axis=0).tolist() if wfs else None
            lam = rl[0].get("lamb", 0.01)
            wr.writerow([rho[0], rho[1], round(abs(rho[0]-rho[1]),2), pred, lam, len(rl),
                         round(mc,3), round(ms,3), round(rh,3), round(pd[0],3), round(pd[1],3),
                         round(om,3), [round(x,3) for x in wm] if wm else None])
    print("saved", os.path.join(RD, "summary.csv"))

    print(f"\n=== SUMMARY [{tag}] ===")
    for (rho, pred), rl in sorted(best.items(), key=lambda kv: (-abs(kv[0][0][0]-kv[0][0][1]), kv[0][1])):
        mc, _ = agg(rl, "mcc"); om, _ = agg(rl, "orth_error")
        wfs = [r["w_final"] for r in rl if r.get("w_final")]
        wm = np.mean([np.sort(np.abs(x))[::-1] for x in wfs], axis=0).tolist() if wfs else None
        lam = rl[0].get("lamb", 0.01)
        print(f"  ρ={rho} {pred:9s} λ={lam} MCC={mc:.3f} orth={om:.3f} "
              f"w={[round(x,2) for x in wm] if wm else None}")


if __name__ == "__main__":
    main()
