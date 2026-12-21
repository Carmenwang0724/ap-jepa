"""Plot v6 fine sweep + extended training results.

Combines v5 and v6 data for:
1. Fine-resolution MCC vs rho1 (whitening only, 60k runs)
2. Extended rho1=0.88 trajectory (200k steps)
3. Combined escape-time scaling plot (v5 + v6)
4. Growth rate vs margin (v5 + v6)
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

RESULTS_DIR = str(REPO_ROOT / "results/synthetic_ou")
RHO2 = 0.7
CRITICAL_RHO1 = np.sqrt(RHO2)


def load(filename):
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def plot_fine_mcc(v5, v6):
    """MCC vs rho1 at finer resolution, whitening only."""
    all_runs = v5 + [r for r in v6 if r.get("n_steps", 60000) == 60000]
    rho1s = sorted(set(r["rho1"] for r in all_runs))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    for rho1 in rho1s:
        runs = [r for r in all_runs if abs(r["rho1"] - rho1) < 1e-4]
        mccs = [r["final_mcc"] for r in runs]
        he2s = [r["final_he2"] for r in runs]
        margin = rho1 ** 2 - RHO2
        ax1.errorbar(rho1, np.mean(mccs), yerr=np.std(mccs) / np.sqrt(len(mccs)),
                     color="#e74c3c", marker="o", capsize=3, markersize=6)
        ax2.errorbar(rho1, np.mean(he2s), yerr=np.std(he2s) / np.sqrt(len(he2s)),
                     color="#e74c3c", marker="s", capsize=3, markersize=6)

    for ax in [ax1, ax2]:
        ax.axvline(CRITICAL_RHO1, color="gray", linestyle="--", linewidth=1, alpha=0.7)
        ax.grid(alpha=0.2)

    ax1.set_ylabel("Final MCC (60k steps)", fontsize=12)
    ax1.set_title("Fine-Resolution Whitening Performance (v5 + v6)", fontsize=13)
    ax1.set_ylim(0.3, 1.0)
    ax2.set_ylabel(r"Final He$_2$ content", fontsize=12)
    ax2.set_xlabel(r"$\rho_1$", fontsize=12)
    ax2.set_ylim(-0.02, 0.8)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v6_fine_mcc.png"), dpi=150)
    plt.close()
    print("Saved v6_fine_mcc.png")


def plot_extended_088(v6):
    """Trajectory for rho1=0.88 at 200k steps."""
    ext_runs = [r for r in v6 if abs(r["rho1"] - 0.88) < 1e-4
                and r.get("n_steps", 60000) == 200000]
    if not ext_runs:
        print("No extended 0.88 runs yet, skipping trajectory plot")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for i, r in enumerate(ext_runs):
        traj = r["trajectory"]
        steps = [t["step"] for t in traj]
        he2 = [t["he2_content"] for t in traj]
        mcc = [t["mcc"] for t in traj]
        ax1.plot(steps, he2, color=colors[i], linewidth=1.5, alpha=0.8,
                 label=f"seed={r['seed']}")
        ax2.plot(steps, mcc, color=colors[i], linewidth=1.5, alpha=0.8,
                 label=f"seed={r['seed']}")

    ax1.axhline(0.15, color="gray", linestyle=":", linewidth=0.8, alpha=0.5,
                label="Escape threshold")
    ax1.set_ylabel(r"He$_2$ content", fontsize=12)
    ax1.set_title(r"Extended Training: $\rho_1=0.88$ (margin $\Delta$=+0.074), 200k steps",
                  fontsize=13)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.2)

    ax2.set_ylabel("MCC", fontsize=12)
    ax2.set_xlabel("Training step", fontsize=12)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v6_extended_088.png"), dpi=150)
    plt.close()
    print("Saved v6_extended_088.png")


def plot_combined_escape_time(v5, v6):
    """Escape-time scaling combining v5 and v6 data."""
    all_runs = v5 + [r for r in v6 if r.get("n_steps", 60000) == 60000]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    meta_margins, meta_escs = [], []
    for r in all_runs:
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
            ax.scatter(margin, 60000, marker="^", color="#95a5a6", alpha=0.4,
                       s=35, zorder=3)

    if meta_margins:
        ax.scatter(meta_margins, meta_escs, color="#e74c3c", s=50, zorder=5,
                   alpha=0.7, edgecolors="darkred", linewidth=0.5,
                   label="Metastable escapes")

        m_arr = np.array(meta_margins)
        e_arr = np.array(meta_escs)

        # Fit both 1/Delta and 1/Delta^2
        C1 = np.median(e_arr * m_arr)
        m_fit = np.linspace(0.03, max(m_arr) * 1.1, 100)
        ax.plot(m_fit, C1 / m_fit, "k--", alpha=0.3, linewidth=1.5,
                label=rf"$\tau \sim 1/\Delta$ (C={C1:.0f})")

        C2 = np.median(e_arr * m_arr ** 2)
        ax.plot(m_fit, C2 / m_fit ** 2, "b:", alpha=0.3, linewidth=1.5,
                label=rf"$\tau \sim 1/\Delta^2$ (C={C2:.0f})")

    ax.scatter([], [], marker="^", color="#95a5a6", alpha=0.4, s=35,
               label="Stable (no escape in 60k)")
    ax.set_xlabel(r"Margin $\Delta = \rho_1^2 - \rho_2$", fontsize=13)
    ax.set_ylabel("Escape step", fontsize=13)
    ax.set_title("Combined Escape Time Scaling (v5 + v6 fine sweep)", fontsize=13)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 65000)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v6_escape_time_combined.png"), dpi=150)
    plt.close()
    print("Saved v6_escape_time_combined.png")


def plot_combined_growth_rate(v5, v6):
    """Growth rate vs margin with v5 + v6 60k data."""
    all_runs = v5 + [r for r in v6 if r.get("n_steps", 60000) == 60000]

    good_rates = []
    for r in all_runs:
        traj = r["trajectory"]
        pts = [(t["step"], t["he2_content"]) for t in traj
               if t["step"] >= 6000 and 0.003 < t["he2_content"] < 0.15]
        if len(pts) < 3:
            continue
        steps = np.array([p[0] for p in pts])
        log_he2 = np.log(np.array([p[1] for p in pts]))
        A = np.vstack([steps, np.ones(len(steps))]).T
        result = np.linalg.lstsq(A, log_he2, rcond=None)
        gamma = result[0][0]
        ss_res = np.sum((log_he2 - A @ result[0]) ** 2)
        ss_tot = np.sum((log_he2 - np.mean(log_he2)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)
        if gamma > 1e-6 and r2 > 0.6:
            good_rates.append({
                "margin": r["rho1"] ** 2 - RHO2,
                "gamma": gamma, "rho1": r["rho1"],
            })

    if len(good_rates) < 3:
        print(f"Only {len(good_rates)} good growth rates, skipping combined plot")
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    margins = np.array([r["margin"] for r in good_rates])
    gammas = np.array([r["gamma"] for r in good_rates])

    ax.scatter(margins, gammas, color="#e74c3c", s=50, alpha=0.8, zorder=5,
               edgecolors="darkred", linewidth=0.5)

    log_m = np.log(margins)
    log_g = np.log(gammas)
    A = np.vstack([log_m, np.ones(len(log_m))]).T
    b, log_a = np.linalg.lstsq(A, log_g, rcond=None)[0]
    a = np.exp(log_a)
    m_fit = np.linspace(min(margins) * 0.8, max(margins) * 1.2, 100)
    ax.plot(m_fit, a * m_fit ** b, "k--", alpha=0.5, linewidth=1.5,
            label=rf"$\gamma = {a:.3f}\,\Delta^{{{b:.1f}}}$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Margin $\Delta = \rho_1^2 - \rho_2$", fontsize=13)
    ax.set_ylabel(r"Growth rate $\gamma$ (per step)", fontsize=13)
    ax.set_title(r"He$_2$ Growth Rate vs Margin (v5 + v6)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v6_growth_rate_combined.png"), dpi=150)
    plt.close()
    print("Saved v6_growth_rate_combined.png")


def main():
    v5 = load("results_v5_dynamics.json")
    v6 = load("results_v6_fine.json")
    print(f"Loaded: {len(v5)} v5 runs, {len(v6)} v6 runs")

    if v6:
        plot_fine_mcc(v5, v6)
        plot_combined_escape_time(v5, v6)
        plot_combined_growth_rate(v5, v6)
    plot_extended_088(v6)

    print(f"\nPlots saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
