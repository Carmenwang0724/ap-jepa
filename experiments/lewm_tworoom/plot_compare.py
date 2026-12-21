"""Plot Experiment 2 results: LeWM vs Sub-JEPA on Two-Room.

Panel A: training pred_loss curves.
Panel B: proprio axis-recovery (R2 / MCC) bar comparison.
Panel C: embedding covariance eigenspectrum (top-k) + participation ratio.
Also renders the Two-Room autocorrelation spectrum (from autocorr_spectrum.json).
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = str(REPO_ROOT / "results/lewm_tworoom")


def main():
    with open(os.path.join(OUT, "compare_results.json")) as f:
        R = json.load(f)
    conds = R["conditions"]
    keys = list(conds.keys())
    colors = {"K=1": "#4C72B0", "K=32": "#C44E52"}

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    # A: training curves
    for k in keys:
        h = conds[k]["history"]
        steps = [x["step"] for x in h]
        pl = [x["pred_loss"] for x in h]
        ax[0].plot(steps, pl, marker="o", ms=3, label=conds[k]["label"],
                   color=colors.get(k, None))
    ax[0].set_xlabel("training step"); ax[0].set_ylabel("prediction loss")
    ax[0].set_title("A. Next-embedding prediction loss"); ax[0].legend(); ax[0].grid(alpha=0.3)

    # B: probe R2 / MCC
    labels = [conds[k]["label"] for k in keys]
    r2 = [conds[k]["probe"]["r2_mean"] for k in keys]
    mcc = [conds[k]["probe"]["mcc"] for k in keys]
    x = np.arange(len(keys)); w = 0.35
    ax[1].bar(x - w/2, r2, w, label="probe $R^2$", color="#55A868")
    ax[1].bar(x + w/2, mcc, w, label="MCC", color="#8172B3")
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels)
    ax[1].set_ylim(0, 1); ax[1].set_title("B. Proprio axis recovery (held-out)")
    ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")
    for i, (a, b) in enumerate(zip(r2, mcc)):
        ax[1].text(i - w/2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
        ax[1].text(i + w/2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8)

    # C: eigenspectrum
    for k in keys:
        eigs = conds[k]["erank"]["top10_eigs"]
        pr = conds[k]["erank"]["participation_ratio"]
        ax[2].plot(range(1, len(eigs) + 1), eigs, marker="s", ms=4,
                   label=f"{conds[k]['label']} (PR={pr:.1f})", color=colors.get(k, None))
    ax[2].set_xlabel("eigenvalue rank"); ax[2].set_ylabel("variance")
    ax[2].set_yscale("log")
    ax[2].set_title("C. Embedding covariance spectrum"); ax[2].legend(); ax[2].grid(alpha=0.3)

    fig.suptitle("Experiment 2 — LeWM vs Sub-JEPA on Two-Room (real pixels)", y=1.02)
    fig.tight_layout()
    p = os.path.join(OUT, "compare_figure.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print("saved", p)

    # Autocorrelation spectrum figure
    ac_path = os.path.join(OUT, "autocorr_spectrum.json")
    if os.path.exists(ac_path):
        with open(ac_path) as f:
            AC = json.load(f)
        prop = AC["signals"]["proprio"]
        fig2, ax2 = plt.subplots(1, 2, figsize=(10, 4))
        rho1 = prop["lag1_rho_sorted_desc"]
        rho5 = prop["lag5_rho_sorted_desc"]
        idx = np.arange(len(rho1))
        ax2[0].bar(idx - 0.2, rho1, 0.4, label="lag-1", color="#4C72B0")
        ax2[0].bar(idx + 0.2, rho5, 0.4, label="lag-5 (frameskip)", color="#C44E52")
        ax2[0].set_xticks(idx); ax2[0].set_xticklabels([f"dim {i+1}" for i in idx])
        ax2[0].set_ylabel(r"autocorrelation $\rho$"); ax2[0].set_ylim(0, 1)
        ax2[0].set_title("Two-Room proprio autocorrelation"); ax2[0].legend(); ax2[0].grid(alpha=0.3, axis="y")
        # danger check: rho1^2 vs rho2
        ax2[1].axis("off")
        txt = "Dangerous-regime check ($\\rho_1^2 > \\rho_2$?)\n\n"
        for lag, rr in [("lag-1", rho1), ("lag-5", rho5)]:
            danger = rr[0] ** 2 > rr[1]
            txt += (f"{lag}:  $\\rho_1$={rr[0]:.3f}, $\\rho_2$={rr[1]:.3f}\n"
                    f"      $\\rho_1^2$={rr[0]**2:.3f}  {'>' if danger else '<'}  $\\rho_2$={rr[1]:.3f}"
                    f"   → {'DANGEROUS' if danger else 'SAFE'}\n\n")
        txt += ("Two-Room's true dynamics are near-isotropic and\n"
                "in the SAFE regime: Exp-1's He2-spoiler mechanism\n"
                "does not apply. Any LeWM→Sub-JEPA gain must come\n"
                "from ambient-embedding over-regularization instead.")
        ax2[1].text(0.02, 0.98, txt, va="top", ha="left", fontsize=10, family="monospace")
        fig2.tight_layout()
        p2 = os.path.join(OUT, "autocorr_figure.png")
        fig2.savefig(p2, dpi=130, bbox_inches="tight")
        print("saved", p2)


if __name__ == "__main__":
    main()
