"""Generate the paper's headline 3-panel figure from released result JSONs."""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = str(REPO_ROOT / "figs")
os.makedirs(FIGDIR, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "font.family": "serif"})
C_ID, C_DI, C_WH, C_GA = "#4477AA", "#CC3311", "#4477AA", "#CC3311"


def panel_A(ax):
    """MCC vs anisotropy gap: identity vs diagonal (Exp 1)."""
    d = json.load(open(str(REPO_ROOT / "third_party/lejepa-id/experiments/results/synthetic_diag/results_v3.json")))
    gaps = {}
    for r in d:
        g = round(r["rho"][0] - r["rho"][1], 3)
        gaps.setdefault((g, r["predictor"]), []).append(r["mcc"])
    gs = sorted({g for (g, _) in gaps})
    for pred, c, mk, lab in [("identity", C_ID, "o", "identity (rotation)"),
                             ("diagonal", C_DI, "s", "diagonal (permutation)")]:
        m = [np.mean(gaps[(g, pred)]) for g in gs]
        s = [np.std(gaps[(g, pred)]) for g in gs]
        ax.errorbar(gs, m, yerr=s, marker=mk, color=c, label=lab, capsize=2, lw=1.6, ms=4)
    ax.set_xlabel(r"anisotropy gap $\Delta\rho=\rho_1-\rho_2$")
    ax.set_ylabel("per-axis MCC")
    ax.set_title("(a) breaking the rotation barrier", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_ylim(0.6, 1.02)


def panel_B(ax):
    """Phase transition: whitening vs added kurtosis penalty, MCC vs rho1 (rho2=0.7)."""
    d = json.load(open(str(REPO_ROOT / "results/synthetic_ou/results_v4.json")))
    agg = {}
    for r in d:
        agg.setdefault((r["rho1"], r["method"]), {"mcc": [], "he2": []})
        agg[(r["rho1"], r["method"])]["mcc"].append(r["mcc"])
        agg[(r["rho1"], r["method"])]["he2"].append(r["he2_content"])
    r1s = sorted({k[0] for k in agg})
    for meth, c, lab in [("whitening", C_WH, "whitening"), ("gaussianity", C_GA, "whitening + kurtosis")]:
        m = [np.mean(agg[(r, meth)]["mcc"]) for r in r1s]
        s = [np.std(agg[(r, meth)]["mcc"]) for r in r1s]
        ax.errorbar(r1s, m, yerr=s, marker="o", color=c, label=lab, capsize=2, lw=1.6, ms=3.5)
    ax.axvline(np.sqrt(0.7), color="gray", ls="--", lw=1)
    ax.text(np.sqrt(0.7) + 0.003, 0.55, r"$\rho_1^2=\rho_2$", fontsize=7.5, color="gray", rotation=90, va="bottom")
    ax.set_xlabel(r"$\rho_1$  (dangerous regime $\rho_1^2>\rho_2=0.7$)")
    ax.set_ylabel("per-axis MCC")
    ax.set_title("(b) the dangerous regime", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.set_ylim(0.35, 1.02)


def panel_C(ax):
    """Rate law: RMS(theta) vs N, log-log, measured vs predicted."""
    d = json.load(open(str(REPO_ROOT / "results/paper/rate/rate_results.json")))
    data = d["sweep_N"]["data"]
    N = [x["N"] for x in data]
    rms = [x["rms_weighted"] for x in data]
    pred = [x["predicted"] for x in data]
    ax.loglog(N, rms, "o", color=C_DI, label="measured RMS", ms=4.5)
    ax.loglog(N, pred, "-", color="k", lw=1.3,
              label=r"$\frac{\sqrt{(1-\rho_1)(1-\rho_2)}}{(\rho_1-\rho_2)\sqrt{N}}$")
    ax.set_xlabel(r"independent pairs $N$")
    ax.set_ylabel(r"RMS recovered angle $\hat\theta$")
    ax.set_title("(c) finite-sample rate", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
    panel_A(axes[0]); panel_B(axes[1]); panel_C(axes[2])
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"fig1_main.{ext}"), bbox_inches="tight")
    print("saved fig1_main.pdf/.png ->", FIGDIR)


if __name__ == "__main__":
    main()
