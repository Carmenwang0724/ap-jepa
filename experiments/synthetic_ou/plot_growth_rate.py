"""Quantitative analysis: He2 exponential growth rate vs margin.
Uses v5 dynamics trajectories. Shows gamma ~ Delta^b with b close to 2."""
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


def fit_growth_rates(results):
    """Fit exponential growth rate for each (rho1, seed) pair."""
    rates = []
    for r in results:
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
        margin = r["rho1"] ** 2 - RHO2
        rates.append({
            "rho1": r["rho1"], "seed": r["seed"], "margin": margin,
            "gamma": gamma, "r2": r2, "n_pts": len(pts),
        })
    return rates


def plot_growth_rate(rates):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Filter to positive gamma with good fit
    good = [r for r in rates if r["gamma"] > 0 and r["r2"] > 0.7]
    margins = np.array([r["margin"] for r in good])
    gammas = np.array([r["gamma"] for r in good])
    rho1s = np.array([r["rho1"] for r in good])

    # Panel 1: gamma vs margin (log-log)
    for rho1 in sorted(set(r["rho1"] for r in good)):
        mask = np.abs(rho1s - rho1) < 1e-4
        ax1.scatter(margins[mask], gammas[mask], s=60, zorder=5, alpha=0.8,
                    label=rf"$\rho_1={rho1:.2f}$")

    if len(good) >= 3:
        log_m = np.log(margins)
        log_g = np.log(gammas)
        A = np.vstack([log_m, np.ones(len(log_m))]).T
        b, log_a = np.linalg.lstsq(A, log_g, rcond=None)[0]
        a = np.exp(log_a)
        m_fit = np.linspace(min(margins) * 0.8, max(margins) * 1.2, 100)
        ax1.plot(m_fit, a * m_fit ** b, "k--", alpha=0.5, linewidth=1.5,
                 label=rf"$\gamma = {a:.3f}\,\Delta^{{{b:.1f}}}$")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Margin $\Delta = \rho_1^2 - \rho_2$", fontsize=13)
    ax1.set_ylabel(r"Growth rate $\gamma$ (per step)", fontsize=13)
    ax1.set_title(r"He$_2$ Exponential Growth Rate vs Margin", fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3, which="both")

    # Panel 2: predicted escape time vs actual
    ax2.set_xlabel(r"Margin $\Delta = \rho_1^2 - \rho_2$", fontsize=13)
    ax2.set_ylabel("Escape time (steps)", fontsize=13)
    ax2.set_title("Predicted vs Actual Escape Times", fontsize=13)

    # Group by rho1, get mean gamma, predict tau
    for rho1 in sorted(set(r["rho1"] for r in good)):
        mask = np.abs(rho1s - rho1) < 1e-4
        mean_gamma = np.mean(gammas[mask])
        margin = rho1 ** 2 - RHO2
        tau_pred = np.log(0.15 / 0.01) / mean_gamma
        ax2.scatter(margin, tau_pred, marker="s", color="steelblue", s=60,
                    zorder=5, alpha=0.8)

    ax2.scatter([], [], marker="s", color="steelblue", s=60,
                label=r"Predicted: $\tau = \ln(0.15/0.01)/\gamma$")

    # Actual escape times from the trajectory data (metastable: peak MCC > 0.92, step >= 10k)
    with open(os.path.join(RESULTS_DIR, "results_v5_dynamics.json")) as f:
        all_results = json.load(f)
    for r in all_results:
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
            margin = r["rho1"] ** 2 - RHO2
            ax2.scatter(margin, esc, marker="o", color="#e74c3c", s=40,
                        zorder=4, alpha=0.6)

    ax2.scatter([], [], marker="o", color="#e74c3c", s=40,
                label="Actual metastable escapes")

    if len(good) >= 3:
        m_fit = np.linspace(0.05, 0.25, 100)
        tau_fit = np.log(0.15 / 0.01) / (a * m_fit ** b)
        ax2.plot(m_fit, tau_fit, "k--", alpha=0.4, linewidth=1.5,
                 label=rf"$\tau \sim 1/\Delta^{{{b:.1f}}}$")

    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 60000)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v5_growth_rate_analysis.png"), dpi=150)
    plt.close()
    print("Saved v5_growth_rate_analysis.png")


def main():
    with open(os.path.join(RESULTS_DIR, "results_v5_dynamics.json")) as f:
        results = json.load(f)
    rates = fit_growth_rates(results)
    print(f"Fitted {len(rates)} growth rates ({sum(1 for r in rates if r['gamma']>0 and r['r2']>0.7)} with good fit)")
    plot_growth_rate(rates)


if __name__ == "__main__":
    main()
