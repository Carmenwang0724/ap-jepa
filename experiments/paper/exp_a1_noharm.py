"""
Experiment A1-noharm: locate the source of the systematic full-probe R2 gap.

Motivation. On the certified safe pair rho=[0.70, 0.50] (exp_downstream, 8 seeds),
full-probe R2 is identity 0.962+-0.009 vs diagonal 0.939+-0.024. Unpaired stds
overlap, but the PAIRED comparison is unambiguous: the diff is negative in 8/8
seeds, Wilcoxon p=0.0078. Full-probe R2 is rotation-invariant, so the
identifiability class cannot explain it; something about the diagonal training
dynamics costs ~0.02 of linear decodability. The no-harm claim (meeting
2026-07-27: "diagonal should not be worse on aggregate metrics") currently fails
in the synthetic tiny-MLP setup, and we need the mechanism before pixels.

Hypotheses:
  H-grad    gradient flowing THROUGH the closed-form w (w depends on the batch,
            so dL/dy picks up an extra term) perturbs optimization.
            -> arm diag_detached: w.detach() before pred.
  H-est     per-batch estimation noise in w (finite-batch w jitters around rho).
            -> arm diag_oracle: w fixed to the true rho, no estimation at all.
            If diag_oracle still shows the gap, the cause is the objective
            geometry itself (weaker prediction pressure: optimal residual
            1-C^2 < 2(1-C)), not estimation or gradients.
  H-shared  shared-seed optimization failures (cf. seed 7 in exp_downstream,
            both arms degraded) inflate the diagonal variance.
            -> visible in per-seed table across arms.

Protocol: identical to exp_downstream (same rho, arch, steps, seeds, whitening
reg) so results pool. All arms share seeds; paired Wilcoxon on every pairing.
Encoders are saved for reuse by exp_label_efficiency.py.

VERDICT (all rounds, 8 seeds each; full-probe / single-coord / cov_err):
  ratio 1:25   identity 0.962/0.786/0.03   diagonal 0.939/0.918/0.03   gap -0.023
  ratio 2:25   identity 0.979/0.748/0.04   diagonal 0.967/0.966/0.03   gap -0.012
  ratio 4:25   identity 0.989/0.753/0.06   diagonal 0.982/0.981/0.05   gap -0.008
  ratio 8:25   identity 0.996/0.715/0.12   diagonal 0.992/0.992/0.09   gap -0.004
  - H-grad refuted (detach changes nothing); H-est ~40% of the legacy gap
    (oracle-w), the rest is loss balance: the diagonal's optimal prediction
    residual is smaller, so at a fixed ratio its pressure against the cov
    penalty is weaker. The legacy 0.962-vs-0.939 report was ~2/3 ratio artifact.
  - The contrast is ratio-robust: identity single-coord stays low and bimodal
    everywhere; diagonal single == full everywhere (every seed axis-aligned).
  - Whitening loosens at 8:25 (cov_err ~0.10-0.12). Operating point: 4:25,
    the largest ratio with cov_err <= ~0.06 in both arms. There, the matched
    no-harm gap is -0.008 (2-3 sigma) against a +0.23 single-coord gain.
  - Report per-arm best-lambda in the pixel protocol; the residual -0.008 is
    the honest synthetic no-harm cost, stated as such, with A2 (L2 planning)
    as the strictly rotation-invariant parity task.
"""
import os, sys, json, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # .../JEPA
SYN = os.path.join(ROOT, "experiments", "synthetic_ou")
sys.path.insert(0, SYN)
from data import MixingFunction        # noqa: E402
from models import Encoder             # noqa: E402
from losses import whitening_loss      # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "paper", "a1_noharm")
CKPT_DIR = os.path.join(OUT_DIR, "encoders")
os.makedirs(CKPT_DIR, exist_ok=True)

RHO = [0.70, 0.50]
D_LATENT, D_OBS = 2, 10
HIDDEN, BATCH, N_STEPS, LR, N_EVAL = 64, 512, 12000, 1e-3, 20000
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]
ARMS = ["identity", "diagonal", "diag_detached", "diag_oracle",
        # round 2 (after round-1 verdict: detach irrelevant, oracle removes ~40% of
        # the gap and 4x the variance; residual -0.014 persists). Hypothesis H-bal:
        # the diagonal's optimal prediction residual is smaller, so its RELATIVE
        # pressure against the fixed 25x cov penalty is weaker. If doubling the
        # pred weight closes the gap, per-arm best-lambda reporting (already the
        # pixel protocol) absorbs the no-harm issue.
        "diag_lp2", "diag_oracle_lp2",
        # round 3 fairness control: give identity the same lam_pred=2 so the
        # comparison is per-arm best-lambda, not a one-sided tuning.
        # Verdict: identity ALSO improves (0.9787 +- 0.0026), gap back to -0.012.
        "identity_lp2",
        # round 4: sweep the pred:cov ratio to its per-arm optimum. Only at each
        # arm's best ratio is a no-harm verdict meaningful. If the gap survives
        # the sweep it is a real (small) trade-off and gets reported as such.
        "identity_lp4", "diag_lp4", "identity_lp8", "diag_lp8"]


def single_coord_r2(h, z):
    best = []
    for k in range(z.shape[1]):
        r2s = []
        for j in range(h.shape[1]):
            hj = h[:, j:j + 1]
            r2s.append(LinearRegression().fit(hj, z[:, k]).score(hj, z[:, k]))
        best.append(max(r2s))
    return best


def full_probe_r2(h, z):
    return [LinearRegression().fit(h, z[:, k]).score(h, z[:, k]) for k in range(z.shape[1])]


def train(arm, seed, device="cpu"):
    rho = torch.tensor(RHO, dtype=torch.float32, device=device)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = MixingFunction(D_LATENT, D_OBS, seed=0).to(device)
    torch.manual_seed(seed); np.random.seed(seed)
    enc = Encoder(D_OBS, D_LATENT, hidden=HIDDEN).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    for step in range(N_STEPS):
        z = torch.randn(BATCH, D_LATENT, device=device)
        eps = torch.randn(BATCH, D_LATENT, device=device)
        zp = rho * z + noise * eps
        with torch.no_grad():
            x, xp = mixing(z), mixing(zp)
        y, yp = enc(x), enc(xp)
        if arm.startswith("identity"):
            pred = y
        elif arm == "diag_detached":
            w = ((y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)).detach()
            pred = w * y
        elif arm.startswith("diag_oracle"):
            pred = rho * y
        else:  # diagonal / diag_lp*
            w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pred = w * y
        lam_pred = float(arm.rsplit("_lp", 1)[1]) if "_lp" in arm else 1.0
        loss = whitening_loss(pred, yp, y, lam_pred=lam_pred)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(N_EVAL, D_LATENT, device=device)
        h_ev = enc(mixing(z_ev))
    h_np, z_np = h_ev.cpu().numpy(), z_ev.cpu().numpy()
    torch.save(enc.state_dict(), os.path.join(CKPT_DIR, f"{arm}_seed{seed}.pt"))
    return {"arm": arm, "seed": seed,
            "full_probe_r2": full_probe_r2(h_np, z_np),
            "single_coord_r2": single_coord_r2(h_np, z_np)}


def main():
    OUT = os.path.join(OUT_DIR, "a1_noharm_results.json")
    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["arm"], r["seed"]) for r in results}
    for arm in ARMS:
        for seed in SEEDS:
            if (arm, seed) in done:
                continue
            t0 = time.time()
            r = train(arm, seed)
            results.append(r)
            print(f"  {arm:>14s} seed={seed} | full={[round(x,3) for x in r['full_probe_r2']]} "
                  f"single={[round(x,3) for x in r['single_coord_r2']]} ({time.time()-t0:.0f}s)",
                  flush=True)
            json.dump(results, open(OUT, "w"), indent=2)

    from scipy.stats import wilcoxon
    print("\n=== paired vs identity (mean over factors) ===", flush=True)
    by = {a: np.array(sorted([(r["seed"], np.mean(r["full_probe_r2"]))
                              for r in results if r["arm"] == a]))[:, 1] for a in ARMS}
    for a in ARMS:
        d = by[a] - by["identity"]
        note = ""
        if a != "identity":
            note = f"  paired diff {d.mean():+.4f}, neg {int((d<0).sum())}/{len(d)}, " \
                   f"p={wilcoxon(by[a], by['identity']).pvalue:.4f}"
        print(f"  {a:>14s}: full_probe R2 {by[a].mean():.4f} +- {by[a].std(ddof=1):.4f}{note}",
              flush=True)


if __name__ == "__main__":
    main()
