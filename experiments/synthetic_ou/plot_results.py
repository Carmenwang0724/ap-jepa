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
    with open(os.path.join(RESULTS_DIR, "results_v3.json")) as f:
        return json.load(f)


def aggregate(results, metric):
    data = {}
    for r in results:
        key = (r["rho1"], r["method"])
        data.setdefault(key, []).append(r[metric])
    out = {}
    for key, vals in data.items():
        out[key] = (np.mean(vals), np.std(vals))
    return out


def plot_phase_transition(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    agg = aggregate(results, "mcc")
    rho1s = sorted(set(r["rho1"] for r in results))

    for method, color, label in [
        ("vicreg", "#e74c3c", "VICReg (whitening)"),
        ("sigreg", "#2ecc71", "SIGReg (Gaussianity)"),
    ]:
        means = [agg[(r, method)][0] for r in rho1s]
        stds = [agg[(r, method)][1] for r in rho1s]
        ax.errorbar(
            rho1s, means, yerr=stds, color=color, marker="o",
            capsize=3, linewidth=2, markersize=6, label=label,
        )

    ax.axvline(
        CRITICAL_RHO1, color="gray", linestyle="--", linewidth=1,
        label=rf"$\rho_1^2 = \rho_2$ ($\rho_1 \approx {CRITICAL_RHO1:.3f}$)",
    )
    ax.set_xlabel(r"$\rho_1$", fontsize=13)
    ax.set_ylabel("MCC (disentanglement)", fontsize=13)
    ax.set_title("Phase Transition: Whitening vs Gaussianity", fontsize=14)
    ax.legend(fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "phase_transition_mcc.png"), dpi=150)
    plt.close()
    print("Saved phase_transition_mcc.png")


def plot_he2_content(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    agg = aggregate(results, "he2_content")
    rho1s = sorted(set(r["rho1"] for r in results))

    for method, color, label in [
        ("vicreg", "#e74c3c", "VICReg"),
        ("sigreg", "#2ecc71", "SIGReg"),
    ]:
        means = [agg[(r, method)][0] for r in rho1s]
        stds = [agg[(r, method)][1] for r in rho1s]
        ax.errorbar(
            rho1s, means, yerr=stds, color=color, marker="s",
            capsize=3, linewidth=2, markersize=6, label=label,
        )

    ax.axvline(
        CRITICAL_RHO1, color="gray", linestyle="--", linewidth=1,
        label=r"$\rho_1^2 = \rho_2$",
    )
    ax.set_xlabel(r"$\rho_1$", fontsize=13)
    ax.set_ylabel(r"$|\mathrm{corr}(h_2, \mathrm{He}_2(z_1))|^2$", fontsize=13)
    ax.set_title(r"Hermite $\mathrm{He}_2(z_1)$ Content in Second Learned Component", fontsize=14)
    ax.legend(fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "he2_content.png"), dpi=150)
    plt.close()
    print("Saved he2_content.png")


def plot_correlation_heatmaps(results):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    targets = [(0.60, r"Safe ($\rho_1=0.60$)"), (0.92, r"Dangerous ($\rho_1=0.92$)")]
    methods_info = [("vicreg", "VICReg"), ("sigreg", "SIGReg")]

    for col, (rho1_target, regime_label) in enumerate(targets):
        for row, (method, method_label) in enumerate(methods_info):
            matching = [
                r for r in results
                if abs(r["rho1"] - rho1_target) < 0.02 and r["method"] == method
            ]
            if not matching:
                continue
            cms = [np.array(r["correlation_matrix"]) for r in matching]
            cm_avg = np.abs(np.mean(cms, axis=0))

            ax = axes[row, col]
            im = ax.imshow(cm_avg, vmin=0, vmax=1, cmap="RdYlGn", aspect="equal")
            ax.set_xticks(range(3))
            ax.set_yticks(range(3))
            ax.set_xticklabels([f"$z_{i+1}$" for i in range(3)])
            ax.set_yticklabels([f"$h_{i+1}$" for i in range(3)])
            ax.set_title(f"{method_label} — {regime_label}", fontsize=11)
            for i in range(3):
                for j in range(3):
                    txt_color = "black" if cm_avg[i, j] > 0.3 else "gray"
                    ax.text(
                        j, i, f"{cm_avg[i, j]:.2f}", ha="center", va="center",
                        fontsize=12, color=txt_color,
                    )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        r"$|\mathrm{corr}|$ between learned ($h$) and true ($z$) dimensions",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "correlation_heatmaps.png"), dpi=150)
    plt.close()
    print("Saved correlation_heatmaps.png")


def plot_predictor_weights(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    agg = {}
    for r in results:
        key = (r["rho1"], r["method"])
        ws = r.get("predictor_weights", [])
        if ws:
            agg.setdefault(key, []).append(ws)
    rho1s = sorted(set(r["rho1"] for r in results))

    for method, color, label in [
        ("vicreg", "#e74c3c", "VICReg"),
        ("sigreg", "#2ecc71", "SIGReg"),
    ]:
        w_maxes = []
        w_mins = []
        w_spreads = []
        for r1 in rho1s:
            ws_list = agg.get((r1, method), [[]])
            spreads = [max(w) - min(w) for w in ws_list]
            w_spreads.append(np.mean(spreads))
        ax.plot(
            rho1s, w_spreads, color=color, marker="D",
            linewidth=2, markersize=6, label=f"{label} (max w - min w)",
        )

    ax.axvline(
        CRITICAL_RHO1, color="gray", linestyle="--", linewidth=1,
        label=r"$\rho_1^2 = \rho_2$",
    )
    ax.set_xlabel(r"$\rho_1$", fontsize=13)
    ax.set_ylabel("Predictor weight spread", fontsize=13)
    ax.set_title("Closed-Form Predictor Weight Differentiation", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "predictor_weights.png"), dpi=150)
    plt.close()
    print("Saved predictor_weights.png")


def main():
    results = load_results()
    plot_phase_transition(results)
    plot_he2_content(results)
    plot_correlation_heatmaps(results)
    plot_predictor_weights(results)
    print(f"\nAll plots saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
