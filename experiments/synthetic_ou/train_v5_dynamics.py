"""v5: escape-time / metastability test.

Tracks He2(z1) content and MCC over training time for WHITENING in the dangerous
regime. Question 1: does rho1=0.88 (just past critical 0.837, He2 barely started in
v4) eventually collapse with longer training? Question 2: how does time-to-collapse
scale with the margin (rho1^2 - rho2)? Prediction from the lemma: the spoiler's
per-step advantage ~ (rho1^2 - rho2), so escape time diverges as rho1^2 -> rho2+.

Only whitening is run (the method that collapses). Gaussianity is the control shown
already-flat in v4.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import torch
import numpy as np
import json
import os
import time

from data import MixingFunction
from models import Encoder
from losses import whitening_loss
from evaluate import compute_mcc, hermite_content

D_LATENT = 2
D_OBS = 10
RHO2 = 0.7
RHO1_VALUES = [0.86, 0.88, 0.90, 0.92, 0.95]
SEEDS = [42, 123, 456, 789, 1337]
HIDDEN = 64
BATCH_SIZE = 512
N_STEPS = 60000
LOG_EVERY = 2000
LR = 1e-3
N_EVAL = 10000
MIXING_SEED = 0
RESULTS_DIR = str(REPO_ROOT / "results/synthetic_ou")
RESULTS_FILE = os.path.join(RESULTS_DIR, "results_v5_dynamics.json")


def closed_form_predictor(y, y_prime):
    w = (y * y_prime).mean(0) / (y.pow(2).mean(0) + 1e-6)
    return w * y, w.detach()


def train_single(rho1, seed, device):
    rhos_t = torch.tensor([rho1, RHO2], dtype=torch.float32, device=device)
    noise_scale = torch.sqrt(1 - rhos_t ** 2)

    mixing = MixingFunction(D_LATENT, D_OBS, seed=MIXING_SEED).to(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    encoder = Encoder(D_OBS, D_LATENT, hidden=HIDDEN).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=LR)

    rng_state = torch.random.get_rng_state()
    torch.manual_seed(seed + 10000)
    z_eval = torch.randn(N_EVAL, D_LATENT, device=device)
    with torch.no_grad():
        x_eval = mixing(z_eval)
    torch.random.set_rng_state(rng_state)

    traj = []

    def log(step):
        encoder.eval()
        with torch.no_grad():
            h_eval = encoder(x_eval)
        mcc_val, _, _ = compute_mcc(h_eval, z_eval)
        hc = hermite_content(h_eval, z_eval)
        traj.append({
            "step": step,
            "mcc": float(mcc_val),
            "he2_content": hc["he2_content"],
        })
        encoder.train()

    encoder.train()
    log(0)
    for step in range(1, N_STEPS + 1):
        z = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        eps = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        z_prime = rhos_t * z + noise_scale * eps
        with torch.no_grad():
            x = mixing(z)
            x_prime = mixing(z_prime)
        y = encoder(x)
        y_prime = encoder(x_prime)
        pred_y, _ = closed_form_predictor(y, y_prime)
        loss = whitening_loss(pred_y, y_prime, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % LOG_EVERY == 0:
            log(step)

    # escape time: first step where He2 content crosses 0.15
    escape_step = None
    for t in traj:
        if t["he2_content"] > 0.15:
            escape_step = t["step"]
            break

    return {
        "rho1": rho1,
        "seed": seed,
        "margin": rho1 ** 2 - RHO2,
        "trajectory": traj,
        "final_mcc": traj[-1]["mcc"],
        "final_he2": traj[-1]["he2_content"],
        "escape_step": escape_step,
    }


def load_existing():
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            return json.load(f)
    return []


def already_done(results, rho1, seed):
    return any(abs(r["rho1"] - rho1) < 1e-4 and r["seed"] == seed for r in results)


def main():
    device = "cpu"
    print(f"v5 dynamics: whitening escape-time, {N_STEPS} steps, log every {LOG_EVERY}", flush=True)
    print(f"Critical rho1={np.sqrt(RHO2):.4f}. Rho1s={RHO1_VALUES}, seeds={SEEDS}\n", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = load_existing()
    print(f"Existing: {len(results)}", flush=True)

    total = len(RHO1_VALUES) * len(SEEDS)
    i = 0
    for rho1 in RHO1_VALUES:
        for seed in SEEDS:
            i += 1
            if already_done(results, rho1, seed):
                print(f"[{i:2d}/{total}] rho1={rho1:.2f} seed={seed:4d} | SKIP", flush=True)
                continue
            t0 = time.time()
            r = train_single(rho1, seed, device)
            dt = time.time() - t0
            results.append(r)
            esc = r["escape_step"]
            esc_s = f"{esc}" if esc is not None else "never"
            print(
                f"[{i:2d}/{total}] rho1={rho1:.2f} seed={seed:4d} | "
                f"final MCC={r['final_mcc']:.3f} He2={r['final_he2']:.3f} "
                f"escape@{esc_s} ({dt:.0f}s)",
                flush=True,
            )
            with open(RESULTS_FILE, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nDone. {len(results)} results in {RESULTS_FILE}", flush=True)


if __name__ == "__main__":
    main()
