"""Main result figure: 4-panel summary of the anisotropic phase transition.

A: Phase transition (v4) — MCC vs rho1
B: He2 content (v4) — spoiler invasion
C: Metastability trajectories (v5) — He2 over training for selected rho1
D: Escape time scaling (v5) — tau diverges near threshold
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

RESULTS_DIR = str(REPO_ROOT / "results/synthetic_ou")
RHO2 = 0.7
CRITICAL_RHO1 = np.sqrt(RHO2)


def load(filename):
    with open(os.path.join(RESULTS_DIR, filename)) as f:
        return json.load(f)


def aggregate(results, metric):
    data = {}
    for r in results:
        key = (r["rho1"], r.get("method", "whitening"))
        data.setdefault(key, []).append(r[metric])
    out = {}
    for key, vals in data.items():
        out[key] = (np.mean(vals), np.std(vals) / np.sqrt(len(vals)))
    return out


def main():
    v4 = load("results_v4.json")
    v5 = load("results_v5_dynamics.json")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # --- Panel A: Phase transition ---
    agg_mcc = aggregate(v4, "mcc")
    rho1s_v4 = sorted(set(r["rho1"] for r in v4))
    for method, color, label in [
        ("whitening", "#e74c3c", "Whitening (cov=I only)"),
        ("gaussianity", "#2ecc71", "Gaussianity (cov=I + kurt=3)"),
    ]:
        means = [agg_mcc[(r, method)][0] for r in rho1s_v4]
        sems = [agg_mcc[(r, method)][1] for r in rho1s_v4]
        ax_a.errorbar(rho1s_v4, means, yerr=sems, color=color, marker="o",
                      capsize=3, linewidth=2, markersize=5, label=label)
    ax_a.axvline(CRITICAL_RHO1, color="gray", linestyle="--", linewidth=1, alpha=0.7,
                 label=rf"$\rho_1^* = \sqrt{{\rho_2}}$")
    ax_a.set_xlabel(r"$\rho_1$", fontsize=12)
    ax_a.set_ylabel("MCC", fontsize=12)
    ax_a.set_title("(A) Phase Transition in Axis Recovery", fontsize=12, fontweight="bold")
    ax_a.legend(fontsize=8, loc="lower left")
    ax_a.set_ylim(-0.05, 1.05)
    ax_a.grid(alpha=0.2)

    # --- Panel B: He2 content ---
    agg_he2 = aggregate(v4, "he2_content")
    for method, color in [("whitening", "#e74c3c"), ("gaussianity", "#2ecc71")]:
        means = [agg_he2[(r, method)][0] for r in rho1s_v4]
        sems = [agg_he2[(r, method)][1] for r in rho1s_v4]
        ax_b.errorbar(rho1s_v4, means, yerr=sems, color=color, marker="s",
                      capsize=3, linewidth=2, markersize=5)
    ax_b.axvline(CRITICAL_RHO1, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax_b.set_xlabel(r"$\rho_1$", fontsize=12)
    ax_b.set_ylabel(r"$|\mathrm{corr}(h_2, \mathrm{He}_2(z_1))|^2$", fontsize=12)
    ax_b.set_title(r"(B) He$_2(z_1)$ Spoiler Content", fontsize=12, fontweight="bold")
    ax_b.set_ylim(-0.05, 0.8)
    ax_b.grid(alpha=0.2)

    # --- Panel C: Trajectories ---
    colors_c = {"0.86": "#3498db", "0.88": "#2ecc71", "0.90": "#f39c12",
                "0.92": "#e74c3c", "0.95": "#9b59b6"}
    for rho1 in [0.86, 0.88, 0.90, 0.92, 0.95]:
        runs = [r for r in v5 if abs(r["rho1"] - rho1) < 1e-4]
        all_steps = sorted(set(t["step"] for r in runs for t in r["trajectory"]))
        he2_by_step = {}
        for step in all_steps:
            vals = [max(t["he2_content"], 1e-4) for r in runs for t in r["trajectory"]
                    if t["step"] == step]
            if vals:
                he2_by_step[step] = np.mean(vals)
        steps = sorted(he2_by_step.keys())
        means = [he2_by_step[s] for s in steps]
        margin = rho1 ** 2 - RHO2
        c = colors_c[f"{rho1:.2f}"]
        ax_c.semilogy(steps, means, color=c, linewidth=2, alpha=0.8,
                      label=rf"$\rho_1={rho1:.2f}$ ($\Delta={margin:+.3f}$)")
    ax_c.axhline(0.15, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
    ax_c.set_xlabel("Training step", fontsize=12)
    ax_c.set_ylabel(r"He$_2$ content (log)", fontsize=12)
    ax_c.set_title("(C) Spoiler Invasion Dynamics (Whitening)", fontsize=12, fontweight="bold")
    ax_c.legend(fontsize=7, loc="lower right")
    ax_c.set_ylim(1e-3, 1.0)
    ax_c.grid(alpha=0.2, which="both")

    # --- Panel D: Escape time ---
    meta_margins, meta_escs = [], []
    for r in v5:
        traj = r["trajectory"]
        peak_mcc = max(t["mcc"] for t in traj)
        if peak_mcc <= 0.92:
            continue
        esc = None
        for t in traj:
            if t["step"] >= 10000 and t["he2_content"] > 0.15:
                esc = t["step"]
                break
        if esc is not None:
            meta_margins.append(r["rho1"] ** 2 - RHO2)
            meta_escs.append(esc)
        elif traj[-1]["he2_content"] < 0.15:
            margin = r["rho1"] ** 2 - RHO2
            ax_d.scatter(margin, 60000, marker="^", color="#95a5a6", alpha=0.5,
                         s=40, zorder=3)

    if meta_margins:
        ax_d.scatter(meta_margins, meta_escs, color="#e74c3c", s=50, zorder=5,
                     alpha=0.8, edgecolors="darkred", linewidth=0.5,
                     label="Metastable escapes")
        m_arr = np.array(meta_margins)
        e_arr = np.array(meta_escs)
        C_fit = np.median(e_arr * m_arr)
        m_fit = np.linspace(0.08, max(m_arr) * 1.1, 100)
        ax_d.plot(m_fit, C_fit / m_fit, "k--", alpha=0.4, linewidth=1.5,
                  label=rf"$\tau \sim C/\Delta$")

    ax_d.scatter([], [], marker="^", color="#95a5a6", alpha=0.5, s=40,
                 label="Stable (no escape)")
    ax_d.set_xlabel(r"Margin $\Delta = \rho_1^2 - \rho_2$", fontsize=12)
    ax_d.set_ylabel("Escape step", fontsize=12)
    ax_d.set_title("(D) Metastable Escape Time Scaling", fontsize=12, fontweight="bold")
    ax_d.legend(fontsize=8, loc="upper right")
    ax_d.set_ylim(0, 65000)
    ax_d.grid(alpha=0.2)

    fig.tight_layout(h_pad=2.5, w_pad=2.0)
    fig.savefig(os.path.join(RESULTS_DIR, "main_figure.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved main_figure.png")


if __name__ == "__main__":
    main()
