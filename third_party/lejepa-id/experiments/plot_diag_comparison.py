"""Comparison plots for the Reacher identity-vs-diagonal predictor experiment.

Loads results/reacher_diag/*/result.json, picks the best lambda per (rho, predictor)
condition by mean R2(h->z) across seeds, and produces:
  Plot A: per-dimension R2 recovery (identity vs diagonal)  -- THE KEY PLOT
  Plot B: learned diagonal predictor weights vs true rho
  Plot C: per-dim R2 vs anisotropy gap |rho1-rho2|
  Plot D: orthogonality error (identity vs diagonal)
plus a summary CSV.
"""
import os, json, glob, csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = "results/reacher_diag"
PLOTS = os.path.join(RESULTS, "plots")
IDENT_C, DIAG_C = "#4C72B0", "#C44E52"


def rho_key(rho):
    if isinstance(rho, (list, tuple)):
        return tuple(round(float(r), 2) for r in rho)
    return (round(float(rho), 2), round(float(rho), 2))


def load_all():
    rows = []
    for p in glob.glob(os.path.join(RESULTS, "*", "result.json")):
        with open(p) as f:
            r = json.load(f)
        r["_rho"] = rho_key(r.get("rho"))
        rows.append(r)
    return rows


def group_best_lambda(rows):
    """Return {(rho,predictor): {lamb: [rows...]}} then pick best lambda per (rho,pred)."""
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g[(r["_rho"], r["predictor"])][r["lamb"]].append(r)
    best = {}
    for key, by_lamb in g.items():
        # best lambda = highest mean r2_hz across seeds
        blamb = max(by_lamb, key=lambda L: np.mean([x["r2_hz"] for x in by_lamb[L]]))
        best[key] = by_lamb[blamb]
    return best


def agg(rowlist, field):
    vals = [r[field] for r in rowlist]
    return float(np.mean(vals)), float(np.std(vals))


def agg_perdim(rowlist):
    arr = np.array([r["r2_hz_per_dim"] for r in rowlist])  # (nseed, 2)
    return arr.mean(0), arr.std(0)


def main():
    os.makedirs(PLOTS, exist_ok=True)
    rows = load_all()
    if not rows:
        print("No results found in", RESULTS); return
    best = group_best_lambda(rows)

    rhos = sorted({k[0] for k in best}, key=lambda t: -(abs(t[0] - t[1])))  # most anisotropic first
    labels = [f"ρ={r[0]:.2f},{r[1]:.2f}\nΔρ={abs(r[0]-r[1]):.2f}" for r in rhos]

    # ---- Plot A: per-dim R2 (KEY) ----
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(rhos)); w = 0.18
    for pi, (pred, off, col) in enumerate([("identity", -1.5, IDENT_C), ("diagonal", 0.5, DIAG_C)]):
        for dim in range(2):
            means, stds = [], []
            for r in rhos:
                rl = best.get((r, pred))
                if rl is None:
                    means.append(np.nan); stds.append(0); continue
                m, s = agg_perdim(rl)
                means.append(m[dim]); stds.append(s[dim])
            pos = x + (off + dim) * w
            hatch = None if dim == 0 else "//"
            ax.bar(pos, means, w, yerr=stds, capsize=3, color=col, hatch=hatch,
                   edgecolor="black", linewidth=0.5,
                   label=f"{pred} dim{dim}")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("per-dimension $R^2(h\\to z)$"); ax.set_ylim(0, 1)
    ax.set_title("Plot A. Per-Dimension R² Recovery: Identity vs Diagonal Predictor")
    ax.legend(ncol=2, fontsize=9); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "A_per_dim_r2.png"), dpi=130)
    print("saved A_per_dim_r2.png")

    # ---- Plot B: learned w vs true rho (diagonal only) ----
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    xs, ys = [], []
    for r in rhos:
        rl = best.get((r, "diagonal"))
        if rl is None:
            continue
        for row in rl:
            w_final = row.get("w_final")
            if not w_final:
                continue
            true_rho = row["_rho"]
            for j in range(len(w_final)):
                xs.append(true_rho[j]); ys.append(abs(w_final[j]))
    if xs:
        ax.scatter(xs, ys, alpha=0.6, color=DIAG_C, edgecolor="black", linewidth=0.4)
    lim = [0.3, 1.05]
    ax.plot(lim, lim, "k--", alpha=0.6, label="y = x")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("true $\\rho_j$"); ax.set_ylabel("learned $|w_j|$")
    ax.set_title("Plot B. Diagonal predictor weights vs true ρ")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "B_weights_vs_rho.png"), dpi=130)
    print("saved B_weights_vs_rho.png")

    # ---- Plot C: mean per-dim R2 vs anisotropy gap ----
    fig, ax = plt.subplots(figsize=(7, 5))
    for pred, col in [("identity", IDENT_C), ("diagonal", DIAG_C)]:
        gaps, means, stds = [], [], []
        for r in rhos:
            rl = best.get((r, pred))
            if rl is None:
                continue
            m, s = agg_perdim(rl)
            gaps.append(abs(r[0] - r[1])); means.append(m.mean()); stds.append(s.mean())
        order = np.argsort(gaps)
        gaps = np.array(gaps)[order]; means = np.array(means)[order]; stds = np.array(stds)[order]
        ax.errorbar(gaps, means, yerr=stds, marker="o", capsize=4, color=col, label=pred)
    ax.set_xlabel("anisotropy gap  $|\\rho_1-\\rho_2|$")
    ax.set_ylabel("mean per-dim $R^2(h\\to z)$"); ax.set_ylim(0, 1)
    ax.set_title("Plot C. Recovery vs anisotropy gap"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "C_r2_vs_gap.png"), dpi=130)
    print("saved C_r2_vs_gap.png")

    # ---- Plot D: orthogonality error ----
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(rhos)); w = 0.35
    for pred, off, col in [("identity", -0.5, IDENT_C), ("diagonal", 0.5, DIAG_C)]:
        means, stds = [], []
        for r in rhos:
            rl = best.get((r, pred))
            if rl is None:
                means.append(np.nan); stds.append(0); continue
            m, s = agg(rl, "orth_error"); means.append(m); stds.append(s)
        ax.bar(x + off * w, means, w, yerr=stds, capsize=3, color=col,
               edgecolor="black", linewidth=0.5, label=pred)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("orthogonality error (lower=better)")
    ax.set_title("Plot D. Orthogonality error: Identity vs Diagonal")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "D_orth_error.png"), dpi=130)
    print("saved D_orth_error.png")

    # ---- Summary CSV ----
    csv_path = os.path.join(RESULTS, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["rho1", "rho2", "gap", "predictor", "best_lamb", "n_seeds",
                     "r2_hz_mean", "r2_hz_std", "r2_dim0_mean", "r2_dim1_mean",
                     "orth_err_mean", "orth_err_std", "r2_sincos_mean", "w_final_mean"])
        for (rho, pred), rl in sorted(best.items(), key=lambda kv: (-abs(kv[0][0][0]-kv[0][0][1]), kv[0][1])):
            m, s = agg(rl, "r2_hz")
            pm, ps = agg_perdim(rl)
            om, os_ = agg(rl, "orth_error")
            sc, _ = agg(rl, "r2_sincos")
            wfs = [r.get("w_final") for r in rl if r.get("w_final")]
            wmean = np.mean([np.abs(w) for w in wfs], axis=0).tolist() if wfs else None
            wr.writerow([rho[0], rho[1], round(abs(rho[0]-rho[1]),2), pred, rl[0]["lamb"],
                         len(rl), round(m,4), round(s,4), round(pm[0],4), round(pm[1],4),
                         round(om,4), round(os_,4), round(sc,4),
                         [round(x,3) for x in wmean] if wmean else None])
    print("saved", csv_path)

    # console summary
    print("\n=== SUMMARY (best lambda per condition) ===")
    for (rho, pred), rl in sorted(best.items(), key=lambda kv: (-abs(kv[0][0][0]-kv[0][0][1]), kv[0][1])):
        pm, _ = agg_perdim(rl); m, _ = agg(rl, "r2_hz"); om, _ = agg(rl, "orth_error")
        print(f"  ρ={rho} {pred:9s} R²(h→z)={m:.3f} per-dim=[{pm[0]:.3f},{pm[1]:.3f}] orth={om:.3f}")


if __name__ == "__main__":
    main()
