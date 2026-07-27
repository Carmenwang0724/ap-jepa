"""
Experiment L (label efficiency): the calibration-cost argument, measured.

Meeting 2026-07-27 reframing: the honest core claim is NOT "identity cannot do
factor-specific tasks" (with enough labels a trainable head inverts any rotation,
AAAI'24; we concede this openly). The claim is LABEL COMPLEXITY: to read single
factors, an identity-class representation must recover a full linear head
(n^2 + n parameters), while a permutation-class representation needs only a
matching plus one affine per factor (2n parameters after an O(n log n)-bit
assignment). The gap therefore lives at SMALL K (few labels) and GROWS WITH n.

This experiment produces the requested figure: single-factor readout R^2 vs the
number of calibration labels K, identity rising toward parity as K grows, with
the gap read backwards at small K.

Protocol (both arms share everything except the head):
  - frozen representation h; K labeled pairs (h_i, z_i); metric = per-factor
    R^2 of the calibrated readout on held-out samples (mean and min over factors),
    averaged over R random calibration draws per K.
  - identity head: full linear map fit on the K pairs.
  - diagonal head: match coordinates to factors by |uncentered cosine| on the K
    pairs (Hungarian; uncentered because both h and z are mean-zero by
    construction, and centered correlation is degenerate at K=2), then fit one
    affine per matched coordinate on the same K pairs.
  - BOTH heads use the same Ridge(alpha=1e-2): at K=2 an exact 2-point affine
    interpolation can have an exploding slope (first run produced R^2 = -6225 on
    one draw); a practitioner would regularize, and applying the identical
    shrinkage to both arms keeps the comparison symmetric.
  - K = 0 is excluded: sign is unidentifiable without labels, so the zero-label
    regime belongs to sign-free tasks (two-sided threshold monitoring), argued
    separately in the text.

Part 1 (trained): the a1_noharm encoders at each arm's best pred:cov ratio
(exp_a1_noharm round-4 sweep; both arms improve away from the legacy ratio, so
using the legacy diagonal encoders would smuggle the lambda-balance artifact
into this figure). rho = [0.70, 0.50], 8 shared seeds, n = 2.
Part 2 (idealized): h = Q(z + sigma*eps) with Haar Q in O(n) vs h = PS(z + sigma*eps)
with random signed permutation PS, sigma = 0.25 (asymptote ~0.94, matching realistic
encoder quality); n in {2, 3, 5, 8, 12}. Summary: K90(n) = labels needed to reach
90% of the arm's own asymptote, with the measured scaling exponent reported as-is.
"""
import os, sys, json, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SYN = os.path.join(ROOT, "experiments", "synthetic_ou")
sys.path.insert(0, SYN)
from data import MixingFunction        # noqa: E402
from models import Encoder             # noqa: E402
from sklearn.linear_model import Ridge             # noqa: E402
from scipy.optimize import linear_sum_assignment   # noqa: E402

RIDGE_ALPHA = 1e-2   # identical shrinkage for both heads (see docstring)

OUT_DIR = os.path.join(ROOT, "results", "paper", "label_efficiency")
os.makedirs(OUT_DIR, exist_ok=True)
ENC_DIR = os.path.join(ROOT, "results", "paper", "a1_noharm", "encoders")

KS = [2, 4, 8, 16, 32, 64, 128, 256, 512]
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
NS_IDEAL = [2, 3, 5, 8, 12]
SIGMA_IDEAL = 0.25
N_EVAL_TRAINED, N_EVAL_IDEAL = 20000, 10000
R_DRAWS_TRAINED, R_DRAWS_IDEAL = 20, 10
N_POOL = 4096          # calibration pool to draw K-subsets from


def identity_head(h_cal, z_cal, h_ev):
    reg = Ridge(alpha=RIDGE_ALPHA).fit(h_cal, z_cal)
    return reg.predict(h_ev)


def diagonal_head(h_cal, z_cal, h_ev):
    # match by |uncentered cosine| on the K calibration pairs
    num = np.abs(h_cal.T @ z_cal)                                  # (n_h, n_z)
    den = (np.linalg.norm(h_cal, axis=0)[:, None]
           * np.linalg.norm(z_cal, axis=0)[None, :] + 1e-12)
    rows, cols = linear_sum_assignment(-num / den)
    zhat = np.zeros((len(h_ev), z_cal.shape[1]))
    for j, k in zip(rows, cols):
        r = Ridge(alpha=RIDGE_ALPHA).fit(h_cal[:, j:j + 1], z_cal[:, k])
        zhat[:, k] = r.predict(h_ev[:, j:j + 1])
    return zhat


def r2_per_factor(zhat, z):
    ss_res = ((z - zhat) ** 2).sum(0)
    ss_tot = ((z - z.mean(0)) ** 2).sum(0)
    return 1.0 - ss_res / ss_tot


def curve(h_pool, z_pool, h_ev, z_ev, head, ks, r_draws, rng):
    out = []
    for K in ks:
        means, mins = [], []
        for _ in range(r_draws):
            idx = rng.choice(len(h_pool), size=K, replace=False)
            r2 = r2_per_factor(head(h_pool[idx], z_pool[idx], h_ev), z_ev)
            means.append(r2.mean()); mins.append(r2.min())
        out.append({"K": K, "r2_mean": float(np.mean(means)),
                    "r2_min": float(np.mean(mins))})
    return out


# Encoder variants at the adjudicated operating point (exp_a1_noharm verdict):
# pred:cov = 4:25, the largest ratio at which whitening stays binding
# (cov_err <= ~0.06 in both arms). lp8 scores higher on full-probe but loosens
# the whitening constraint (cov_err ~0.10-0.12), leaving the theory's premises.
VARIANTS = {"identity": "identity_lp4", "diagonal": "diag_lp4"}


def part1_trained():
    rows = []
    mixing = MixingFunction(2, 10, seed=0)
    for arm, head in [("identity", identity_head), ("diagonal", diagonal_head)]:
        variant = VARIANTS[arm]
        for seed in SEEDS:
            ck = os.path.join(ENC_DIR, f"{variant}_seed{seed}.pt")
            enc = Encoder(10, 2, hidden=64)
            enc.load_state_dict(torch.load(ck, map_location="cpu"))
            enc.eval()
            rng = np.random.default_rng(1000 + seed)
            with torch.no_grad():
                z_pool = torch.randn(N_POOL, 2)
                z_ev = torch.randn(N_EVAL_TRAINED, 2)
                h_pool = enc(mixing(z_pool)).numpy()
                h_ev = enc(mixing(z_ev)).numpy()
            c = curve(h_pool, z_pool.numpy(), h_ev, z_ev.numpy(),
                      head, KS, R_DRAWS_TRAINED, rng)
            rows.append({"part": "trained", "arm": arm, "seed": seed, "n": 2, "curve": c})
            print(f"  trained {arm:>8s} seed={seed} "
                  f"K=2:{c[0]['r2_mean']:.3f} K=512:{c[-1]['r2_mean']:.3f}", flush=True)
    return rows


def part2_idealized():
    rows = []
    for n in NS_IDEAL:
        for seed in SEEDS[:8]:
            rng = np.random.default_rng(2000 + 97 * n + seed)
            z_pool = rng.standard_normal((N_POOL, n))
            z_ev = rng.standard_normal((N_EVAL_IDEAL, n))
            noise_p = rng.standard_normal((N_POOL, n)) * SIGMA_IDEAL
            noise_e = rng.standard_normal((N_EVAL_IDEAL, n)) * SIGMA_IDEAL
            Q = np.linalg.qr(rng.standard_normal((n, n)))[0]       # Haar rotation
            perm = rng.permutation(n)
            signs = rng.choice([-1.0, 1.0], size=n)
            PS = np.zeros((n, n)); PS[perm, np.arange(n)] = signs  # signed permutation
            for arm, M, head in [("identity", Q, identity_head),
                                 ("diagonal", PS, diagonal_head)]:
                h_pool = (z_pool + noise_p) @ M.T
                h_ev = (z_ev + noise_e) @ M.T
                c = curve(h_pool, z_pool, h_ev, z_ev, head, KS, R_DRAWS_IDEAL, rng)
                rows.append({"part": "idealized", "arm": arm, "seed": seed,
                             "n": n, "curve": c})
        print(f"  idealized n={n} done", flush=True)
    return rows


def k90(curve_rows):
    """Smallest K (log-interpolated) reaching 90% of the arm's own asymptote."""
    ks = np.array([p["K"] for p in curve_rows], float)
    r2 = np.array([p["r2_mean"] for p in curve_rows], float)
    target = 0.9 * r2[-1]
    if r2[0] >= target:
        return float(ks[0])
    for i in range(1, len(ks)):
        if r2[i] >= target:
            lo, hi = np.log(ks[i - 1]), np.log(ks[i])
            f = (target - r2[i - 1]) / (r2[i] - r2[i - 1] + 1e-12)
            return float(np.exp(lo + f * (hi - lo)))
    return float("nan")


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_ID, C_DI = "#4477AA", "#CC3311"
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))

    ax = axes[0]
    for arm, c in [("identity", C_ID), ("diagonal", C_DI)]:
        rs = [r for r in rows if r["part"] == "trained" and r["arm"] == arm]
        M = np.array([[p["r2_mean"] for p in r["curve"]] for r in rs])
        m, s = M.mean(0), M.std(0, ddof=1)
        ax.errorbar(KS, m, yerr=s, marker="o", color=c, capsize=2, lw=1.6, ms=3.5,
                    label=f"{arm} + {'full linear head' if arm=='identity' else 'matched affine'}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("calibration labels $K$")
    ax.set_ylabel("single-factor readout $R^2$")
    ax.set_title("trained encoders, $n=2$, $\\rho=[0.70,0.50]$", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25, lw=0.5)

    ax = axes[1]
    KI = {K: i for i, K in enumerate(KS)}
    for arm, c in [("identity", C_ID), ("diagonal", C_DI)]:
        for K, ls, mk in [(8, "-", "s"), (32, "--", "^")]:
            ns, m, s = [], [], []
            for n in NS_IDEAL:
                vv = [r["curve"][KI[K]]["r2_mean"] for r in rows
                      if r["part"] == "idealized" and r["arm"] == arm and r["n"] == n]
                ns.append(n); m.append(np.mean(vv)); s.append(np.std(vv, ddof=1))
            ax.errorbar(ns, m, yerr=s, marker=mk, ls=ls, color=c, capsize=2,
                        lw=1.6, ms=3.5, label=f"{arm}, $K={K}$")
    ax.set_xticks(NS_IDEAL); ax.set_xticklabels(NS_IDEAL)
    ax.set_ylim(-0.05, 1.02)
    ax.set_xlabel("latent dimension $n$")
    ax.set_ylabel("single-factor readout $R^2$")
    ax.set_title("fixed label budget, idealized rotation vs permutation", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.25, lw=0.5)

    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(OUT_DIR, f"fig_label_efficiency.{ext}"), dpi=200)
    print(f"figure -> {OUT_DIR}/fig_label_efficiency.png", flush=True)


def main():
    t0 = time.time()
    rows = part1_trained() + part2_idealized()
    json.dump(rows, open(os.path.join(OUT_DIR, "label_eff_results.json"), "w"), indent=1)
    plot(rows)

    print("\n=== small-K gap (trained, n=2, K=8) ===", flush=True)
    for arm in ["identity", "diagonal"]:
        rs = [r for r in rows if r["part"] == "trained" and r["arm"] == arm]
        v = np.array([r["curve"][2]["r2_mean"] for r in rs])   # K=8
        print(f"  {arm:>8s}: R2(K=8) = {v.mean():.3f} +- {v.std(ddof=1):.3f}", flush=True)
    print(f"({time.time()-t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
