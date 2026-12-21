"""v6: fine sweep + extended training.

Two parts:
A) Dense rho1 sweep around the transition (0.89-0.915), 60k steps, whitening only.
   Fills in the gap between "stable" (0.88) and "rapid collapse" (0.92).
B) Extended training at rho1=0.88 (200k steps). Tests whether the small-margin
   regime eventually collapses given enough time. Prediction: yes, with escape
   time ~ C/0.074 ~ 36k steps (but v5 showed no escape in 60k, so maybe 100-200k).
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
HIDDEN = 64
BATCH_SIZE = 512
LR = 1e-3
N_EVAL = 10000
MIXING_SEED = 0
SEEDS = [42, 123, 456, 789, 1337]
RESULTS_DIR = str(REPO_ROOT / "results/synthetic_ou")
RESULTS_FILE = os.path.join(RESULTS_DIR, "results_v6_fine.json")

EXPERIMENTS = [
    # Part A: fine sweep, 60k steps, log every 2000
    {"rho1": 0.89, "n_steps": 60000, "log_every": 2000},
    {"rho1": 0.895, "n_steps": 60000, "log_every": 2000},
    {"rho1": 0.90, "n_steps": 60000, "log_every": 2000},
    {"rho1": 0.905, "n_steps": 60000, "log_every": 2000},
    {"rho1": 0.91, "n_steps": 60000, "log_every": 2000},
    {"rho1": 0.915, "n_steps": 60000, "log_every": 2000},
    # Part B: extended rho1=0.88, 200k steps, log every 5000
    {"rho1": 0.88, "n_steps": 200000, "log_every": 5000},
]


def closed_form_predictor(y, y_prime):
    w = (y * y_prime).mean(0) / (y.pow(2).mean(0) + 1e-6)
    return w * y, w.detach()


def train_single(rho1, seed, n_steps, log_every, device):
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
    for step in range(1, n_steps + 1):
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
        if step % log_every == 0:
            log(step)

    escape_step = None
    for t in traj:
        if t["he2_content"] > 0.15:
            escape_step = t["step"]
            break

    return {
        "rho1": rho1,
        "seed": seed,
        "n_steps": n_steps,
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


def already_done(results, rho1, seed, n_steps):
    return any(
        abs(r["rho1"] - rho1) < 1e-4
        and r["seed"] == seed
        and r.get("n_steps", 60000) == n_steps
        for r in results
    )


def main():
    device = "cpu"
    total_runs = len(EXPERIMENTS) * len(SEEDS)
    print(f"v6 fine sweep + extended: {total_runs} runs", flush=True)
    print(f"Critical rho1={np.sqrt(RHO2):.4f}\n", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = load_existing()
    print(f"Existing: {len(results)}", flush=True)

    i = 0
    for exp in EXPERIMENTS:
        rho1 = exp["rho1"]
        n_steps = exp["n_steps"]
        log_every = exp["log_every"]
        margin = rho1 ** 2 - RHO2
        for seed in SEEDS:
            i += 1
            if already_done(results, rho1, seed, n_steps):
                print(f"[{i:2d}/{total_runs}] rho1={rho1:.3f} {n_steps//1000}k seed={seed:4d} | SKIP",
                      flush=True)
                continue
            t0 = time.time()
            r = train_single(rho1, seed, n_steps, log_every, device)
            dt = time.time() - t0
            results.append(r)
            esc = r["escape_step"]
            esc_s = f"{esc}" if esc is not None else "never"
            print(
                f"[{i:2d}/{total_runs}] rho1={rho1:.3f} {n_steps//1000}k seed={seed:4d} | "
                f"MCC={r['final_mcc']:.3f} He2={r['final_he2']:.3f} "
                f"esc@{esc_s} ({dt:.0f}s)",
                flush=True,
            )
            with open(RESULTS_FILE, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nDone. {len(results)} results in {RESULTS_FILE}", flush=True)


if __name__ == "__main__":
    main()
