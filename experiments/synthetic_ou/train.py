from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import torch
import numpy as np
import json
import os
import sys
import time

from data import MixingFunction
from models import Encoder
from losses import vicreg_loss, sigreg_loss
from evaluate import compute_mcc, hermite_content, axis_recovery_error, correlation_matrix

RHO1_VALUES = [0.50, 0.60, 0.70, 0.80, 0.84, 0.88, 0.92, 0.95]
RHO2 = 0.7
RHO3 = 0.5
SEEDS = [42, 123, 456]
METHODS = ["vicreg", "sigreg"]
D_LATENT = 3
D_OBS = 10
HIDDEN = 64
BATCH_SIZE = 512
N_STEPS = 10000
LR = 1e-3
N_EVAL = 10000
MIXING_SEED = 0
RESULTS_DIR = str(REPO_ROOT / "results/synthetic_ou")
RESULTS_FILE = os.path.join(RESULTS_DIR, "results_v3.json")


def closed_form_predictor(y, y_prime):
    w = (y * y_prime).mean(0) / (y.pow(2).mean(0) + 1e-6)
    return w * y, w.detach()


def train_single(rho1, method, seed, device):
    rhos = [rho1, RHO2, RHO3]
    rhos_t = torch.tensor(rhos, dtype=torch.float32, device=device)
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

    loss_fn = vicreg_loss if method == "vicreg" else sigreg_loss

    encoder.train()
    for step in range(N_STEPS):
        z = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        eps = torch.randn(BATCH_SIZE, D_LATENT, device=device)
        z_prime = rhos_t * z + noise_scale * eps
        with torch.no_grad():
            x = mixing(z)
            x_prime = mixing(z_prime)

        y = encoder(x)
        y_prime = encoder(x_prime)
        pred_y, _ = closed_form_predictor(y, y_prime)
        loss = loss_fn(pred_y, y_prime, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    encoder.eval()
    with torch.no_grad():
        h_eval = encoder(x_eval)
        z_small = z_eval[:512]
        eps_small = torch.randn_like(z_small)
        zp_small = rhos_t * z_small + noise_scale * eps_small
        _, w_final = closed_form_predictor(
            encoder(mixing(z_small)), encoder(mixing(zp_small))
        )

    mcc_val, _, _ = compute_mcc(h_eval, z_eval)
    hc = hermite_content(h_eval, z_eval)
    are = axis_recovery_error(h_eval, z_eval)
    cm = correlation_matrix(h_eval, z_eval)

    return {
        "rho1": rho1,
        "method": method,
        "seed": seed,
        "mcc": float(mcc_val),
        "he2_content": hc["he2_content"],
        "linear_content": hc["linear_content"],
        "axis_recovery_error": float(are),
        "correlation_matrix": cm.tolist(),
        "predictor_weights": w_final.cpu().tolist(),
    }


def load_existing():
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            return json.load(f)
    return []


def already_done(results, rho1, method, seed):
    return any(
        abs(r["rho1"] - rho1) < 1e-4 and r["method"] == method and r["seed"] == seed
        for r in results
    )


def main():
    device = "cpu"
    crit = np.sqrt(RHO2)
    print(f"Device: {device} | Critical: rho1={crit:.4f}", flush=True)
    print(f"Config: hidden={HIDDEN}, steps={N_STEPS}, bs={BATCH_SIZE}\n", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = load_existing()
    print(f"Existing results: {len(results)}", flush=True)

    total = len(RHO1_VALUES) * len(METHODS) * len(SEEDS)
    i = 0

    for rho1 in RHO1_VALUES:
        for method in METHODS:
            for seed in SEEDS:
                i += 1
                if already_done(results, rho1, method, seed):
                    print(f"[{i:3d}/{total}] rho1={rho1:.2f} {method:>7s} seed={seed:3d} | SKIP", flush=True)
                    continue
                t0 = time.time()
                result = train_single(rho1, method, seed, device)
                dt = time.time() - t0
                results.append(result)
                pw = result["predictor_weights"]
                print(
                    f"[{i:3d}/{total}] rho1={rho1:.2f} {method:>7s} seed={seed:3d} | "
                    f"MCC={result['mcc']:.4f}  He2={result['he2_content']:.4f}  "
                    f"w={[f'{w:.3f}' for w in pw]}  ({dt:.1f}s)",
                    flush=True,
                )

        with open(RESULTS_FILE, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nDone. {len(results)} results in {RESULTS_FILE}", flush=True)


if __name__ == "__main__":
    main()
