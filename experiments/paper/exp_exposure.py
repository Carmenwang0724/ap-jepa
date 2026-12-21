"""
Experiment (spoiler exposure is a dial, not a label): the dangerous-regime collapse of
whitening+diagonal depends on whether the observation map g makes the harmonic He2(z1)
*representable* by the encoder. We make this a controlled knob rather than a property of two
hand-chosen maps.

Base map: the GELU MLP mixing that does NOT expose the spoiler (Table-1 map). We add a tunable
amount of harmonic content: g_alpha(z) = base(z) + alpha * (z1^2 - 1) * v, with v a fixed random
unit vector in R^{d_obs}. At alpha=0 the observations carry no explicit z1^2 and whitening+diagonal
stays in the axis basin; as alpha grows, He2(z1) becomes easy to extract, the spoiler basin becomes
reachable, and whitening collapses while its He2 content rises. This dials the metastable transition
continuously, so the Table-1-vs-Exp-3 difference is a property of exposure one can control.

Dangerous regime rho=[0.95,0.60] (rho1^2=0.9025 > 0.60) throughout; diagonal predictor + whitening.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np
import torch, torch.nn as nn

SYN = str(REPO_ROOT / "experiments/synthetic_ou")
sys.path.insert(0, SYN)
from models import Encoder            # noqa: E402
from losses import whitening_loss     # noqa: E402
from evaluate import compute_mcc, hermite_content  # noqa: E402

OUT_DIR = str(REPO_ROOT / "results/paper/exposure")
os.makedirs(OUT_DIR, exist_ok=True)

RHO = [0.95, 0.60]
D_LATENT, D_OBS = 2, 10
BATCH, N_STEPS, LR, N_EVAL, HIDDEN = 512, 15000, 1e-3, 10000, 64
ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
SEEDS = [0, 1, 2]


def base_mixing(seed=0):
    st = torch.random.get_rng_state(); torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, D_OBS))
    net.requires_grad_(False); torch.random.set_rng_state(st)
    return net


def make_v(seed=0):
    st = torch.random.get_rng_state(); torch.manual_seed(1000 + seed)
    v = torch.randn(D_OBS); v = v / v.norm()
    torch.random.set_rng_state(st)
    return v


class ExposedMixing:
    def __init__(self, alpha, seed=0):
        self.base = base_mixing(seed); self.alpha = alpha; self.v = make_v(seed)
    def __call__(self, z):
        out = self.base(z)
        if self.alpha != 0.0:
            he2 = (z[:, 0:1] ** 2 - 1.0)          # (B,1)
            out = out + self.alpha * he2 * self.v  # broadcast (B,d_obs)
        return out


def train(alpha, seed, device="cpu"):
    rho = torch.tensor(RHO, dtype=torch.float32, device=device)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = ExposedMixing(alpha, seed=0)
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
        w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
        pred = w * y
        loss = whitening_loss(pred, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(N_EVAL, D_LATENT, device=device)
        h_ev = enc(mixing(z_ev))
        mcc, _, _ = compute_mcc(h_ev, z_ev)
        hc = hermite_content(h_ev, z_ev)
    return {"alpha": alpha, "seed": seed, "mcc": float(mcc), "he2_content": hc["he2_content"]}


def main():
    OUT = os.path.join(OUT_DIR, "exposure_results.json")
    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["alpha"], r["seed"]) for r in results}
    for alpha in ALPHAS:
        for seed in SEEDS:
            if (alpha, seed) in done:
                continue
            t0 = time.time()
            r = train(alpha, seed)
            results.append(r)
            print(f"alpha={alpha:.2f} seed={seed} | MCC={r['mcc']:.3f} He2={r['he2_content']:.3f} ({time.time()-t0:.0f}s)", flush=True)
            json.dump(results, open(OUT, "w"), indent=2)
    print("\n=== summary (mean over seeds) ===", flush=True)
    for alpha in ALPHAS:
        ms = [r["mcc"] for r in results if r["alpha"] == alpha]
        hs = [r["he2_content"] for r in results if r["alpha"] == alpha]
        print(f"  alpha={alpha:.2f}: MCC={np.mean(ms):.3f}+/-{np.std(ms):.3f}  He2={np.mean(hs):.3f}", flush=True)
    print(f"\nSaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
