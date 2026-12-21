"""
Experiment M (mixing robustness): is the diagonal-predictor axis recovery an artifact of
one particular random observation map g, or does it hold across qualitatively different
nonlinear mixings? We fix a highly anisotropic 2D spectrum rho=[0.95,0.50] (where the
identity/diagonal gap is largest) and sweep the mixing FAMILY and mixing SEED, comparing
identity vs diagonal (whitening reg, the verified clean setup).

Mixing families (all frozen, d_latent=2 -> d_obs=10):
  - leakyrelu : 2->128->128->10  LeakyReLU(0.2)   (the default used in the main experiment)
  - tanh      : 2->128->128->10  Tanh
  - deep_gelu : 2->96->96->96->10 GELU            (deeper, different nonlinearity)
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn

SYN = str(REPO_ROOT / "experiments/synthetic_ou")
sys.path.insert(0, SYN)
from models import Encoder            # noqa: E402
from losses import whitening_loss     # noqa: E402
from evaluate import compute_mcc      # noqa: E402

OUT_DIR = str(REPO_ROOT / "results/paper/mixing")
os.makedirs(OUT_DIR, exist_ok=True)

# Safe regime (rho1^2 <= rho2): isolates robustness of the rotation-break to the mixing family,
# without entangling it with the dangerous-regime He2 spoiler (which is mixing-exposure dependent).
RHO = [0.70, 0.50]
D_LATENT, D_OBS = 2, 10
BATCH, N_STEPS, LR, N_EVAL, HIDDEN = 512, 12000, 1e-3, 10000, 64
MIX_SEEDS = [0, 1, 2]
ENC_SEEDS = [0, 1, 2]


def make_mixing(family, seed):
    st = torch.random.get_rng_state()
    torch.manual_seed(seed)
    if family == "leakyrelu":
        net = nn.Sequential(nn.Linear(2, 128), nn.LeakyReLU(0.2),
                            nn.Linear(128, 128), nn.LeakyReLU(0.2), nn.Linear(128, D_OBS))
    elif family == "tanh":
        net = nn.Sequential(nn.Linear(2, 128), nn.Tanh(),
                            nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, D_OBS))
    elif family == "deep_gelu":
        net = nn.Sequential(nn.Linear(2, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU(),
                            nn.Linear(96, 96), nn.GELU(), nn.Linear(96, D_OBS))
    else:
        raise ValueError(family)
    net.requires_grad_(False)
    torch.random.set_rng_state(st)
    return net


def train(family, mix_seed, predictor, enc_seed, device="cpu"):
    rho = torch.tensor(RHO, dtype=torch.float32, device=device)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = make_mixing(family, mix_seed).to(device)
    torch.manual_seed(enc_seed); np.random.seed(enc_seed)
    enc = Encoder(D_OBS, D_LATENT, hidden=HIDDEN).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    for step in range(N_STEPS):
        z = torch.randn(BATCH, D_LATENT, device=device)
        eps = torch.randn(BATCH, D_LATENT, device=device)
        zp = rho * z + noise * eps
        with torch.no_grad():
            x, xp = mixing(z), mixing(zp)
        y, yp = enc(x), enc(xp)
        if predictor == "diagonal":
            w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pred = w * y
        else:
            pred = y
        loss = whitening_loss(pred, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(N_EVAL, D_LATENT, device=device)
        h_ev = enc(mixing(z_ev))
        mcc, _, _ = compute_mcc(h_ev, z_ev)
        w_final = None
        if predictor == "diagonal":
            z2 = torch.randn(4096, D_LATENT, device=device)
            z2p = rho * z2 + noise * torch.randn_like(z2)
            y2, y2p = enc(mixing(z2)), enc(mixing(z2p))
            w_final = ((y2 * y2p).mean(0) / (y2.pow(2).mean(0) + 1e-6)).cpu().tolist()
    return {"family": family, "mix_seed": mix_seed, "predictor": predictor,
            "enc_seed": enc_seed, "mcc": float(mcc), "w_final": w_final}


def main():
    OUT = os.path.join(OUT_DIR, "mixing_results.json")
    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["family"], r["mix_seed"], r["predictor"], r["enc_seed"]) for r in results}
    families = ["leakyrelu", "tanh", "deep_gelu"]
    total = len(families) * len(MIX_SEEDS) * 2 * len(ENC_SEEDS)
    for family in families:
        for ms in MIX_SEEDS:
            for predictor in ["identity", "diagonal"]:
                for es in ENC_SEEDS:
                    if (family, ms, predictor, es) in done:
                        continue
                    t0 = time.time()
                    r = train(family, ms, predictor, es)
                    results.append(r)
                    print(f"[{len(results):2d}/{total}] {family:>9s} mix{ms} {predictor:>8s} enc{es} | "
                          f"MCC={r['mcc']:.3f} ({time.time()-t0:.0f}s)", flush=True)
                    json.dump(results, open(OUT, "w"), indent=2)
    print("\n=== summary (mean MCC over mix & enc seeds) ===", flush=True)
    for family in families:
        for predictor in ["identity", "diagonal"]:
            ms_ = [r["mcc"] for r in results if r["family"] == family and r["predictor"] == predictor]
            print(f"  {family:>9s} {predictor:>8s}: MCC={np.mean(ms_):.3f} +/- {np.std(ms_):.3f} (n={len(ms_)})", flush=True)
    print(f"\nSaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
