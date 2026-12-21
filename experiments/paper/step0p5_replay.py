"""
Step 0.5: synthetic replay of the MEASURED DMC spectra (last gate before GPU).

Runs the verified synthetic-OU harness with the OU spectrum set to the values measured
by step0_spectrum.py, so we observe diagonal-vs-identity (and whitening-vs-gaussianity)
at exactly the spectra the pixel experiments will face. Pre-registered predictions:

  reacher_vel_pair  rho=[0.45,0.30] safe, gap 0.15   -> diagonal beats identity (>= +0.08 MCC)
  point_mass_null   rho=[0.34,0.33] isotropic        -> parity (|diff| <= 0.05), no harm
  cheetah_ladder5   5 near-degenerate safe factors    -> modest advantage (inverse-gap law)
  cartpole_danger   rho=[0.769,0.316] ratio 4.4 > 2   -> whitening degraded w/ He2 content;
                                                        gaussianity rescues (both w/ diagonal)

CPU-only; ~40-70 min total. Resume-safe (skips finished cells).
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time, argparse
import numpy as np
import torch

SYN = str(REPO_ROOT / "experiments/synthetic_ou")
sys.path.insert(0, SYN)
from data import MixingFunction            # noqa: E402
from models import Encoder                 # noqa: E402
from losses import whitening_loss, gaussianity_loss   # noqa: E402
from scipy.optimize import linear_sum_assignment      # noqa: E402

OUT_DIR = str(REPO_ROOT / "results/paper/step0p5")
os.makedirs(OUT_DIR, exist_ok=True)
OUT = os.path.join(OUT_DIR, "replay_results.json")

BATCH, LR, HIDDEN = 512, 1e-3, 64
OBS_PER_DIM = 5                      # d_obs = 5 * n (realdyn convention)

CONDITIONS = [
    # measured at step0 delta_best=7: rho=[0.686, 0.504] (matches old fs-8 [0.687, 0.472])
    dict(name="reacher_vel_pair", rho=[0.69, 0.50], preds=["identity", "diagonal"],
         regs=["whitening"], seeds=list(range(10)), steps=12000,
         expect="diagonal reliable (min-MCC high, tight std); identity bimodal across seeds"),
    dict(name="point_mass_null", rho=[0.34, 0.33], preds=["identity", "diagonal"],
         regs=["whitening"], seeds=[0, 1, 2], steps=12000,
         expect="parity: |diff| <= 0.05"),
    # measured cheetah ladder at delta=10: e^{-lambda_i * 10}
    dict(name="cheetah_ladder5", rho=[0.57, 0.52, 0.43, 0.41, 0.40],
         preds=["identity", "diagonal"], regs=["whitening"], seeds=[0, 1, 2], steps=15000,
         expect="modest diagonal advantage (near-degenerate ladder, inverse-gap law)"),
    # measured cartpole cart/pole at delta=30: ratio 4.38 (deep dangerous)
    dict(name="cartpole_danger", rho=[0.769, 0.316], preds=["diagonal"],
         regs=["whitening", "gaussianity"], seeds=[0, 1, 2, 3, 4], steps=12000,
         expect="whitening low MCC / high He2; gaussianity rescues"),
]


def per_axis_mcc(h, z):
    C = np.zeros((h.shape[1], z.shape[1]))
    for i in range(h.shape[1]):
        for j in range(z.shape[1]):
            C[i, j] = abs(np.corrcoef(h[:, i], z[:, j])[0, 1])
    ri, ci = linear_sum_assignment(-C)
    return float(C[ri, ci].mean()), {int(c): int(r) for r, c in zip(ri, ci)}


def he2_content(h, z, assign):
    """corr^2 between the recovered coordinate assigned to the FAST factor (z2)
    and He2 of the SLOW factor (z1^2 - 1)."""
    he2 = z[:, 0] ** 2 - 1.0
    col = assign.get(1)                    # recovered coordinate matched to z_2
    if col is None:
        return None
    return float(np.corrcoef(h[:, col], he2)[0, 1] ** 2)


def train(rho_vec, pred_type, reg, seed, steps, device="cpu"):
    n = len(rho_vec)
    rho = torch.tensor(rho_vec, dtype=torch.float32, device=device)
    noise = torch.sqrt(1 - rho ** 2)
    mixing = MixingFunction(n, OBS_PER_DIM * n, seed=0).to(device)
    torch.manual_seed(seed); np.random.seed(seed)
    enc = Encoder(OBS_PER_DIM * n, n, hidden=HIDDEN).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    loss_fn = gaussianity_loss if reg == "gaussianity" else whitening_loss
    for step in range(steps):
        z = torch.randn(BATCH, n, device=device)
        zp = rho * z + noise * torch.randn(BATCH, n, device=device)
        with torch.no_grad():
            x, xp = mixing(z), mixing(zp)
        y, yp = enc(x), enc(xp)
        if pred_type == "diagonal":
            w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pred = w * y
        else:
            pred = y
        loss = loss_fn(pred, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        z_ev = torch.randn(20000, n, device=device)
        h_ev = enc(mixing(z_ev)).cpu().numpy()
        z_np = z_ev.cpu().numpy()
        w_final = None
        if pred_type == "diagonal":
            z2 = torch.randn(4096, n, device=device)
            z2p = rho * z2 + noise * torch.randn_like(z2)
            y2, y2p = enc(mixing(z2)), enc(mixing(z2p))
            w_final = ((y2 * y2p).mean(0) / (y2.pow(2).mean(0) + 1e-6)).cpu().tolist()
    m, assign = per_axis_mcc(h_ev, z_np)
    he2 = he2_content(h_ev, z_np, assign) if n == 2 else None
    return {"mcc": m, "he2": he2, "w_final": w_final}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    results = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["name"], r["pred"], r["reg"], r["seed"]) for r in results}
    conds = CONDITIONS
    if args.smoke:
        conds = [dict(CONDITIONS[0], seeds=[0], steps=300)]

    for c in conds:
        for pred in c["preds"]:
            for reg in c["regs"]:
                for seed in c["seeds"]:
                    key = (c["name"], pred, reg, seed)
                    if key in done:
                        continue
                    t0 = time.time()
                    r = train(c["rho"], pred, reg, seed, c["steps"])
                    row = {"name": c["name"], "rho": c["rho"], "pred": pred,
                           "reg": reg, "seed": seed, **r}
                    results.append(row)
                    print(f"[{c['name']}] {pred}/{reg} seed={seed}: "
                          f"MCC={r['mcc']:.3f} He2={r['he2']} w={r['w_final']} "
                          f"({time.time()-t0:.0f}s)", flush=True)
                    json.dump(results, open(OUT, "w"), indent=2)

    # ---------- summary vs pre-registered predictions ----------
    print("\n=========== STEP 0.5 SUMMARY vs PREDICTIONS ===========", flush=True)
    import collections
    agg = collections.defaultdict(list)
    for r in results:
        agg[(r["name"], r["pred"], r["reg"])].append(r)
    for c in CONDITIONS:
        print(f"\n[{c['name']}] rho={c['rho']}  EXPECT: {c['expect']}", flush=True)
        for pred in c["preds"]:
            for reg in c["regs"]:
                rs = agg.get((c["name"], pred, reg), [])
                if not rs:
                    continue
                mccs = [r["mcc"] for r in rs]
                he2s = [r["he2"] for r in rs if r["he2"] is not None]
                he2_str = f" He2={np.mean(he2s):.3f}" if he2s else ""
                print(f"  {pred:>8s}/{reg:<11s}: MCC={np.mean(mccs):.3f}+-{np.std(mccs):.3f}"
                      f"{he2_str}  (n={len(rs)})", flush=True)
    print(f"\nSaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
