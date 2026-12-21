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


def load_results():
    with open(os.path.join(RESULTS_DIR, "results_v4.json")) as f:
        return json.load(f)


def aggregate(results, metric):
    data = {}
    for r in results:
        key = (r["rho1"], r["method"])
        data.setdefault(key, []).append(r[metric])
    out = {}
    for key, vals in data.items():
        out[key] = (np.mean(vals), np.std(vals) / np.sqrt(len(vals)))
    return out


def plot_phase_transition(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    agg = aggregate(results, "mcc")
    rho1s = sorted(set(r["rho1"] for r in results))

    for method, color, label in [
        ("whitening", "#e74c3c", "Whitening (cov=I only)"),
        ("gaussianity", "#2ecc71", "Gaussianity (cov=I + kurtosis=3)"),
    ]:
        means = [agg[(r, method)][0] for r in rho1s]
        sems = [agg[(r, method)][1] for r in rho1s]
        ax.errorbar(
            rho1s, means, yerr=sems, color=color, marker="o",
            capsize=3, linewidth=2, markersize=6, label=label,
        )

    ax.axvline(
        CRITICAL_RHO1, color="gray", linestyle="--", linewidth=1,
        label=rf"$\rho_1^2 = \rho_2$ ($\rho_1 \approx {CRITICAL_RHO1:.3f}$)",
    )
    ax.set_xlabel(r"$\rho_1$", fontsize=13)
    ax.set_ylabel("MCC (disentanglement)", fontsize=13)
    ax.set_title("Phase Transition: 2D Latent, Whitening vs Gaussianity\n(same covariance penalty, differ only in kurtosis)", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v4_phase_transition.png"), dpi=150)
    plt.close()
    print("Saved v4_phase_transition.png")


def plot_he2_content(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    agg = aggregate(results, "he2_content")
    rho1s = sorted(set(r["rho1"] for r in results))

    for method, color, label in [
        ("whitening", "#e74c3c", "Whitening"),
        ("gaussianity", "#2ecc71", "Gaussianity"),
    ]:
        means = [agg[(r, method)][0] for r in rho1s]
        sems = [agg[(r, method)][1] for r in rho1s]
        ax.errorbar(
            rho1s, means, yerr=sems, color=color, marker="s",
            capsize=3, linewidth=2, markersize=6, label=label,
        )

    ax.axvline(
        CRITICAL_RHO1, color="gray", linestyle="--", linewidth=1,
        label=r"$\rho_1^2 = \rho_2$",
    )
    ax.set_xlabel(r"$\rho_1$", fontsize=13)
    ax.set_ylabel(r"$|\mathrm{corr}(h_2, \mathrm{He}_2(z_1))|^2$", fontsize=13)
    ax.set_title(r"$\mathrm{He}_2(z_1)$ Content: Does whitening-only admit the nonlinear spoiler?", fontsize=13)
    ax.legend(fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v4_he2_content.png"), dpi=150)
    plt.close()
    print("Saved v4_he2_content.png")


def plot_predictor_weights(results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rho1s = sorted(set(r["rho1"] for r in results))

    for ax, (method, title) in zip(axes, [
        ("whitening", "Whitening"), ("gaussianity", "Gaussianity"),
    ]):
        w1_means, w2_means, w1_sems, w2_sems = [], [], [], []
        for r1 in rho1s:
            ws = [r["predictor_weights"] for r in results
                  if abs(r["rho1"] - r1) < 1e-4 and r["method"] == method]
            w1 = [w[0] for w in ws]
            w2 = [w[1] for w in ws]
            w1_means.append(np.mean(w1))
            w2_means.append(np.mean(w2))
            w1_sems.append(np.std(w1) / np.sqrt(len(w1)))
            w2_sems.append(np.std(w2) / np.sqrt(len(w2)))

        ax.errorbar(rho1s, w1_means, yerr=w1_sems, marker="o", capsize=3,
                     linewidth=2, label=r"$w_1$ (pred. for dim 1)")
        ax.errorbar(rho1s, w2_means, yerr=w2_sems, marker="s", capsize=3,
                     linewidth=2, label=r"$w_2$ (pred. for dim 2)")
        ax.plot(rho1s, rho1s, "k--", alpha=0.3, label=r"$\rho_1$ (ideal $w_1$)")
        ax.axhline(0.7, color="gray", linestyle=":", alpha=0.3, label=r"$\rho_2=0.7$ (ideal $w_2$)")
        ax.axvline(CRITICAL_RHO1, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel(r"$\rho_1$", fontsize=12)
        ax.set_ylabel("Predictor weight", fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.legend(fontsize=9, loc="upper left")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)

    fig.suptitle("Closed-Form Predictor Weights vs True Autocorrelations", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v4_predictor_weights.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved v4_predictor_weights.png")


def plot_correlation_heatmaps(results):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    targets = [(0.65, r"Safe ($\rho_1=0.65$)"), (0.92, r"Dangerous ($\rho_1=0.92$)")]
    methods_info = [("whitening", "Whitening"), ("gaussianity", "Gaussianity")]

    for col, (rho1_target, regime_label) in enumerate(targets):
        for row, (method, method_label) in enumerate(methods_info):
            matching = [
                r for r in results
                if abs(r["rho1"] - rho1_target) < 0.02 and r["method"] == method
            ]
            if not matching:
                continue
            # Align each seed's corr matrix to canonical z-ordering before averaging.
            # The encoder's dim ordering is arbitrary per seed, so row-permute each
            # matrix via Hungarian matching so row i ~ z_i, then take abs and average.
            aligned = []
            for r in matching:
                cm = np.array(r["correlation_matrix"])
                row_ind, col_ind = linear_sum_assignment(-np.abs(cm))
                # Reorder rows so row i maps to z_i (col i)
                perm = np.argsort(col_ind)
                aligned.append(np.abs(cm[row_ind[perm], :]))
            cm_avg = np.mean(aligned, axis=0)
            d = cm_avg.shape[0]

            ax = axes[row, col]
            im = ax.imshow(cm_avg, vmin=0, vmax=1, cmap="RdYlGn", aspect="equal")
            ax.set_xticks(range(d))
            ax.set_yticks(range(d))
            ax.set_xticklabels([f"$z_{i+1}$" for i in range(d)])
            ax.set_yticklabels([f"$h_{i+1}$" for i in range(d)])
            ax.set_title(f"{method_label} — {regime_label}", fontsize=11)
            for i in range(d):
                for j in range(d):
                    txt_color = "black" if cm_avg[i, j] > 0.3 else "gray"
                    ax.text(
                        j, i, f"{cm_avg[i, j]:.2f}", ha="center", va="center",
                        fontsize=14, color=txt_color,
                    )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        r"$|\mathrm{corr}|$ between learned ($h$) and true ($z$) — 2D latent",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v4_correlation_heatmaps.png"), dpi=150)
    plt.close()
    print("Saved v4_correlation_heatmaps.png")


def main():
    results = load_results()
    print(f"Loaded {len(results)} results")
    plot_phase_transition(results)
    plot_he2_content(results)
    plot_predictor_weights(results)
    plot_correlation_heatmaps(results)
    print(f"\nAll plots saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
