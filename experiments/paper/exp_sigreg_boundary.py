"""
Experiment SB (SIGReg at the boundary): does the gaussianity arm hold at the
pixel cells' own n and spectra?

Evidence gap this closes (pre-GPU): the rescue evidence for the gaussianity
regularizer is n = 2 (cartpole danger replay, 5/5 rescued) and the failure
evidence is n = 5 (harmonic-basket expulsion, marginal tests blind). The pixel
cells sit between: Cell-II n = 3, Cell-III n = 4. The main arms now carry
SIGReg, so the paper needs the invasion rate AT these n and spectra, not an
interpolation between two anecdotes.

Design. OU factors at the certified cell spectra:
  cell II  (delta=56, measured):        rho = [0.514, 0.267, 0.234]
  cell III (delta=11, OU-extrapolated): rho = [0.542, 0.484, 0.395, 0.378]
Observation x = MLP(z) + alpha * He2(z_slowest) * v with a fixed random
direction v. alpha = 0 reproduces the classic replay blind spot (the mixing
exposes only the factors); alpha = 0.6 makes the spoiler explicitly visible,
the adversarial case the nonparametric audits say real renders can contain
(cheetah He2(rootz) decays slower than the rho^2 law). Diagonal predictor in
all arms; regularizer in {whitening, gaussianity (kurtosis surrogate)}.

Pre-registered readouts per run: max_j |corr(h_j, He2(z_slow))| (invasion
content), per-factor best single-coordinate R2 (is the fastest factor
expelled?), MCC.

VERDICT (rounds 1+2, 8 seeds per condition):
  blind (alpha=0):    whitening 1/16 invaded across cells, gaussianity 0/16.
                      Replicates the escape-rate law at the cells' margins
                      (II g ~ +0.03 boundary, III OU-margin negative); the
                      cartpole 2/5 invasions lived at g = 0.275, deep regime.
  exposed (alpha=.6): 8/8 invaded in EVERY (cell, regularizer, lam_pred in
                      {1,4}) condition. The lam_pred deconfound REFUTES the
                      ratio explanation. The remaining and sufficient
                      explanation is the construction: the injected spoiler is
                      a LINEAR component of x while factors must be extracted
                      through the MLP mixing, so the game becomes extraction
                      cost, not spectrum. Real renders give harmonics no such
                      shortcut; alpha=0.6 is an adversarial upper bound, not a
                      cell-risk estimate. What it does establish: when spoiler
                      extraction is as cheap as factor extraction, DILUTION
                      defeats marginal tests already at n = 3 (a half-He2
                      coordinate has kurtosis ~6, finitely penalized), which
                      generalizes the n = 5 basket finding.
Protocol consequence: the boundary cells' defense = the favorable blind-case
rates plus the mandatory per-epoch He2 monitor; the pixel invasion rate is
measured, not assumed. No lambda change (a lambda cannot buy back the exposed
case, and the blind case is stable at both). Caveat: kurtosis surrogate;
Insight 19 showed surrogate and real sliced-CF agree at n = 5 on admission.
"""
import os, sys, json, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "synthetic_ou"))
from data import MixingFunction        # noqa: E402
from models import Encoder             # noqa: E402
from losses import whitening_loss, gaussianity_loss  # noqa: E402
from sklearn.linear_model import LinearRegression    # noqa: E402
from scipy.optimize import linear_sum_assignment     # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "paper", "sigreg_boundary")
os.makedirs(OUT_DIR, exist_ok=True)

SPECTRA = {"II": [0.514, 0.267, 0.234],
           "III": [0.542, 0.484, 0.395, 0.378]}
ALPHAS = [0.0, 0.6]
REGS = ["whitening", "gaussianity"]
SEEDS = list(range(8))
D_OBS, HIDDEN, BATCH, N_STEPS, LR, N_EVAL = 10, 64, 512, 12000, 1e-3, 20000
# Round 1 ran everything at lam_pred = 4.0 (the a1_noharm no-harm operating
# ratio) and BOTH regularizers fell 8/8 under explicit exposure, contradicting
# the n=2 cartpole rescue (which was measured at lam_pred = 1). Deconfound:
# the rebalancing that fixes no-harm also cuts the kurtosis defense's relative
# weight 4x. Round 2 reruns the exposed conditions at lam_pred = 1.
LAM_PREDS = [4.0, 1.0]


def train(cell, alpha, reg, seed, lam_pred=4.0, device="cpu"):
    rho = torch.tensor(SPECTRA[cell], dtype=torch.float32)
    n = len(rho)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = MixingFunction(n, D_OBS, seed=0).to(device)
    gen = torch.Generator().manual_seed(777)
    v = torch.randn(D_OBS, generator=gen)
    v = v / v.norm()
    torch.manual_seed(seed); np.random.seed(seed)
    enc = Encoder(D_OBS, n, hidden=HIDDEN).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    loss_fn = whitening_loss if reg == "whitening" else gaussianity_loss
    for step in range(N_STEPS):
        z = torch.randn(BATCH, n)
        zp = rho * z + noise * torch.randn(BATCH, n)
        with torch.no_grad():
            he2 = (z[:, :1] ** 2 - 1) / np.sqrt(2)
            he2p = (zp[:, :1] ** 2 - 1) / np.sqrt(2)
            x = mixing(z) + alpha * he2 * v
            xp = mixing(zp) + alpha * he2p * v
        y, yp = enc(x), enc(xp)
        w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
        loss = loss_fn(w * y, yp, y, lam_pred=lam_pred)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(N_EVAL, n)
        he2_ev = (z_ev[:, :1] ** 2 - 1) / np.sqrt(2)
        h = enc(mixing(z_ev) + alpha * he2_ev * v).numpy()
    z_np = z_ev.numpy()
    hs = (h - h.mean(0)) / (h.std(0) + 1e-8)
    he2_s = ((z_np[:, 0] ** 2 - 1) - (z_np[:, 0] ** 2 - 1).mean())
    he2_s = he2_s / (he2_s.std() + 1e-8)
    he2_content = float(np.abs(hs.T @ he2_s).max() / len(h))
    zs = (z_np - z_np.mean(0)) / (z_np.std(0) + 1e-8)
    C = np.abs(hs.T @ zs) / len(h)
    rows, cols = linear_sum_assignment(-C)
    mcc = float(C[rows, cols].mean())
    single = []
    for k in range(n):
        best = max(LinearRegression().fit(h[:, j:j+1], z_np[:, k])
                   .score(h[:, j:j+1], z_np[:, k]) for j in range(n))
        single.append(float(best))
    return dict(cell=cell, alpha=alpha, reg=reg, seed=seed, lam_pred=lam_pred,
                he2_content=he2_content, mcc=mcc,
                single_coord_r2=single,
                fastest_r2=single[-1])


def main():
    OUT = os.path.join(OUT_DIR, "sigreg_boundary_results.json")
    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["cell"], r["alpha"], r["reg"], r["seed"], r.get("lam_pred", 4.0))
            for r in results}
    for cell in SPECTRA:
        for alpha in ALPHAS:
            for reg in REGS:
                for lp in LAM_PREDS:
                    if lp == 1.0 and alpha == 0.0:
                        continue          # deconfound targets the exposed case
                    for seed in SEEDS:
                        if (cell, alpha, reg, seed, lp) in done:
                            continue
                        t0 = time.time()
                        r = train(cell, alpha, reg, seed, lam_pred=lp)
                        results.append(r)
                        print(f"  {cell} a={alpha} {reg:>10s} lp={lp:g} s={seed} | "
                              f"He2={r['he2_content']:.2f} MCC={r['mcc']:.3f} "
                              f"fastest={r['fastest_r2']:.2f} ({time.time()-t0:.0f}s)",
                              flush=True)
                        json.dump(results, open(OUT, "w"), indent=1)
    print("\n=== summary: mean He2 content / invasion count (He2 > 0.4) / MCC ===")
    for cell in SPECTRA:
        for alpha in ALPHAS:
            for reg in REGS:
                for lp in LAM_PREDS:
                    rs = [r for r in results
                          if (r["cell"], r["alpha"], r["reg"],
                              r.get("lam_pred", 4.0)) == (cell, alpha, reg, lp)]
                    if not rs:
                        continue
                    he2 = np.array([r["he2_content"] for r in rs])
                    mcc = np.mean([r["mcc"] for r in rs])
                    print(f"  {cell} a={alpha} {reg:>10s} lp={lp:g}: "
                          f"He2 {he2.mean():.2f} invaded {(he2 > 0.4).sum()}/{len(rs)}"
                          f"  MCC {mcc:.3f}", flush=True)


if __name__ == "__main__":
    main()
