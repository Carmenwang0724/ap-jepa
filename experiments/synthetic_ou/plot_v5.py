"""Plot v5 escape-time dynamics: He2 content and MCC over training for whitening."""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = str(REPO_ROOT / "results/synthetic_ou")
RHO2 = 0.7
CRITICAL_RHO1 = np.sqrt(RHO2)


def load_results():
    with open(os.path.join(RESULTS_DIR, "results_v5_dynamics.json")) as f:
        return json.load(f)


def plot_he2_trajectories(results):
    """He2 content over training time, one line per seed, one panel per rho1."""
    rho1s = sorted(set(r["rho1"] for r in results))
    fig, axes = plt.subplots(1, len(rho1s), figsize=(4 * len(rho1s), 4), sharey=True)
    if len(rho1s) == 1:
        axes = [axes]

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for ax, rho1 in zip(axes, rho1s):
        runs = [r for r in results if abs(r["rho1"] - rho1) < 1e-4]
        for i, r in enumerate(runs):
            traj = r["trajectory"]
            steps = [t["step"] for t in traj]
            he2 = [t["he2_content"] for t in traj]
            ax.plot(steps, he2, color=colors[i], alpha=0.7, linewidth=1.5,
                    label=f's={r["seed"]}')
        ax.axhline(0.15, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
        margin = rho1 ** 2 - RHO2
        ax.set_title(rf"$\rho_1={rho1:.2f}$ ($\Delta={margin:+.3f}$)", fontsize=11)
        ax.set_xlabel("Training step")
        ax.set_xlim(0, None)
        ax.grid(alpha=0.2)
        if ax == axes[0]:
            ax.set_ylabel(r"$|\mathrm{corr}(h_2, \mathrm{He}_2(z_1))|^2$")
        ax.legend(fontsize=7, loc="upper left")

    axes[0].set_ylim(-0.02, 1.0)
    fig.suptitle("Whitening: He₂(z₁) invasion dynamics over training", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v5_he2_trajectories.png"), dpi=150,
                bbox_inches="tight")
    plt.close()
    print("Saved v5_he2_trajectories.png")


def plot_mcc_trajectories(results):
    """MCC over training time, one line per seed, one panel per rho1."""
    rho1s = sorted(set(r["rho1"] for r in results))
    fig, axes = plt.subplots(1, len(rho1s), figsize=(4 * len(rho1s), 4), sharey=True)
    if len(rho1s) == 1:
        axes = [axes]

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for ax, rho1 in zip(axes, rho1s):
        runs = [r for r in results if abs(r["rho1"] - rho1) < 1e-4]
        for i, r in enumerate(runs):
            traj = r["trajectory"]
            steps = [t["step"] for t in traj]
            mcc = [t["mcc"] for t in traj]
            ax.plot(steps, mcc, color=colors[i], alpha=0.7, linewidth=1.5,
                    label=f's={r["seed"]}')
        margin = rho1 ** 2 - RHO2
        ax.set_title(rf"$\rho_1={rho1:.2f}$ ($\Delta={margin:+.3f}$)", fontsize=11)
        ax.set_xlabel("Training step")
        ax.set_xlim(0, None)
        ax.grid(alpha=0.2)
        if ax == axes[0]:
            ax.set_ylabel("MCC")
        ax.legend(fontsize=7, loc="lower left")

    axes[0].set_ylim(-0.05, 1.05)
    fig.suptitle("Whitening: MCC over training (collapse dynamics)", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v5_mcc_trajectories.png"), dpi=150,
                bbox_inches="tight")
    plt.close()
    print("Saved v5_mcc_trajectories.png")


def plot_escape_time_vs_margin(results):
    """Escape time vs margin. Separates metastable escapes (seed first converges,
    then collapses) from immediate collapses (never entered good basin)."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    rho1s = sorted(set(r["rho1"] for r in results))

    meta_margins, meta_escs = [], []
    imm_margins = []

    for rho1 in rho1s:
        margin = rho1 ** 2 - RHO2
        runs = [r for r in results if abs(r["rho1"] - rho1) < 1e-4]
        for r in runs:
            traj = r["trajectory"]
            peak_mcc = max(t["mcc"] for t in traj)
            converged = peak_mcc > 0.92

            esc = None
            for t in traj:
                if t["step"] >= 10000 and t["he2_content"] > 0.15:
                    esc = t["step"]
                    break

            if converged and esc is not None:
                meta_margins.append(margin)
                meta_escs.append(esc)
            elif not converged and traj[-1]["he2_content"] > 0.15:
                imm_margins.append(margin)
            elif traj[-1]["he2_content"] < 0.15:
                max_step = max(t["step"] for t in traj)
                ax.scatter(margin, max_step, marker="^", color="#95a5a6", alpha=0.5,
                           s=40, zorder=3)

    if meta_margins:
        ax.scatter(meta_margins, meta_escs, color="#e74c3c", s=50, zorder=5,
                   alpha=0.8, edgecolors="darkred", linewidth=0.5,
                   label="Metastable escape (converged, then collapsed)")

        m_arr = np.array(meta_margins)
        e_arr = np.array(meta_escs)
        C_fit = np.median(e_arr * m_arr)
        m_fit = np.linspace(0.08, max(m_arr) * 1.1, 100)
        ax.plot(m_fit, C_fit / m_fit, "k--", alpha=0.4, linewidth=1.5,
                label=rf"$\tau \sim C/\Delta$, C={C_fit:.0f}")

    if imm_margins:
        ax.scatter(imm_margins, [1000] * len(imm_margins), color="#f39c12",
                   marker="x", s=50, zorder=4, alpha=0.7, linewidths=2,
                   label="Immediate collapse (never converged)")

    ax.scatter([], [], marker="^", color="#95a5a6", alpha=0.5, s=40,
               label="Stable (no escape in 60k steps)")
    ax.set_xlabel(r"Margin $\Delta = \rho_1^2 - \rho_2$", fontsize=13)
    ax.set_ylabel("Escape step", fontsize=13)
    ax.set_title("Metastability: Escape Time Diverges Near the Phase Transition",
                 fontsize=13)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim(0, 65000)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v5_escape_time.png"), dpi=150)
    plt.close()
    print("Saved v5_escape_time.png")


def plot_he2_log_growth(results):
    """Log-scale He2 growth over time, comparing rho1 values. Shows invasion rate ~ margin."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"0.86": "#3498db", "0.88": "#2ecc71", "0.90": "#f39c12",
              "0.92": "#e74c3c", "0.95": "#9b59b6"}

    for rho1 in sorted(set(r["rho1"] for r in results)):
        runs = [r for r in results if abs(r["rho1"] - rho1) < 1e-4]
        all_steps = sorted(set(t["step"] for r in runs for t in r["trajectory"]))
        he2_by_step = {}
        for step in all_steps:
            vals = []
            for r in runs:
                for t in r["trajectory"]:
                    if t["step"] == step:
                        vals.append(max(t["he2_content"], 1e-4))
            if vals:
                he2_by_step[step] = (np.mean(vals), np.std(vals) / np.sqrt(len(vals)))

        steps = sorted(he2_by_step.keys())
        means = [he2_by_step[s][0] for s in steps]
        margin = rho1 ** 2 - RHO2
        c = colors.get(f"{rho1:.2f}", "gray")
        ax.semilogy(steps, means, color=c, linewidth=2, alpha=0.8,
                    label=rf"$\rho_1={rho1:.2f}$ ($\Delta={margin:+.3f}$)")

    ax.axhline(0.15, color="gray", linestyle=":", linewidth=0.8, alpha=0.5,
               label="Escape threshold")
    ax.set_xlabel("Training step", fontsize=13)
    ax.set_ylabel(r"$|\mathrm{corr}(h_2, \mathrm{He}_2(z_1))|^2$ (log scale)", fontsize=12)
    ax.set_title("He₂ Invasion Rate Scales with Margin (Whitening Only)", fontsize=13)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_ylim(1e-3, 1.0)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v5_he2_log_growth.png"), dpi=150)
    plt.close()
    print("Saved v5_he2_log_growth.png")


def main():
    results = load_results()
    print(f"Loaded {len(results)} results")
    plot_he2_trajectories(results)
    plot_mcc_trajectories(results)
    plot_escape_time_vs_margin(results)
    plot_he2_log_growth(results)
    print(f"\nAll plots saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
