"""Experiment 2, Step 2: Measure the anisotropic autocorrelation spectrum of the
Two-Room latent dynamics, and test whether the *dangerous regime* rho_1^2 > rho_2
(from Experiment 1's theory) actually occurs in this real world-model benchmark.

Reads the LeWM tworoom.h5 dataset. Computes, WITHIN each episode (respecting
ep_offset / ep_len so autocorrelation never crosses episode boundaries), the
per-dimension lag-1 autocorrelation rho_i for:
  - proprio     (2D agent position -- the state used for planning/eval)
  - observation (10D fuller state)

It also accounts for the LeWM frameskip=5: the world model predicts embeddings
5 environment steps apart, so the *effective* autocorrelation seen by the loss is
rho^5. We report both the raw lag-1 spectrum and the lag-5 (frameskip) spectrum.

Outputs:
  - results/lewm_tworoom/autocorr_spectrum.json
  - saves small state arrays to results/lewm_tworoom/states/*.npy for reuse
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os
import sys
import json
import numpy as np
import h5py

HOME = os.environ.get("STABLEWM_HOME", os.path.expanduser("~/.stable-wm"))
OUT_DIR = str(REPO_ROOT / "results/lewm_tworoom")
STATE_DIR = os.path.join(OUT_DIR, "states")
FRAMESKIP = 5


def per_episode_lag_autocorr(data, offsets, lengths, lag=1):
    """Mean per-dimension lag-k autocorrelation, computed within episodes and
    aggregated by pooling (numerator/denominator summed across episodes).

    data: (N, D) float array
    offsets, lengths: (E,) episode start offsets and lengths
    """
    N, D = data.shape
    num = np.zeros(D)
    den = np.zeros(D)
    for off, ln in zip(offsets, lengths):
        if ln <= lag:
            continue
        seg = data[off:off + ln]              # (ln, D)
        seg = seg - seg.mean(0, keepdims=True)
        a = seg[:-lag]
        b = seg[lag:]
        num += (a * b).sum(0)
        den += (seg * seg).sum(0)             # normalize by total variance of the segment
    den = np.where(den == 0, 1e-12, den)
    return num / den


def describe(f):
    print("=== datasets ===", flush=True)
    for k in f.keys():
        print(f"  {k}: {f[k].shape} {f[k].dtype}")


def main():
    h5path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HOME, "tworoom.h5")
    os.makedirs(STATE_DIR, exist_ok=True)
    with h5py.File(h5path, "r") as f:
        describe(f)
        ep_offset = f["ep_offset"][:]
        ep_len = f["ep_len"][:]
        proprio = f["proprio"][:].astype(np.float64)
        observation = f["observation"][:].astype(np.float64)
        action = f["action"][:].astype(np.float64)
        pos_agent = f["pos_agent"][:].astype(np.float64)
        pos_target = f["pos_target"][:].astype(np.float64)

    # Save small arrays for later reuse (so we can delete the 12GB h5).
    np.save(os.path.join(STATE_DIR, "proprio.npy"), proprio.astype(np.float32))
    np.save(os.path.join(STATE_DIR, "observation.npy"), observation.astype(np.float32))
    np.save(os.path.join(STATE_DIR, "action.npy"), action.astype(np.float32))
    np.save(os.path.join(STATE_DIR, "ep_offset.npy"), ep_offset)
    np.save(os.path.join(STATE_DIR, "ep_len.npy"), ep_len)

    n_ep = len(ep_len)
    print(f"\nEpisodes: {n_ep} | steps: {proprio.shape[0]} | "
          f"mean ep_len: {ep_len.mean():.1f} (min {ep_len.min()}, max {ep_len.max()})", flush=True)

    report = {"n_episodes": int(n_ep), "n_steps": int(proprio.shape[0]),
              "frameskip": FRAMESKIP, "signals": {}}

    for name, data in [("proprio", proprio), ("observation", observation),
                       ("pos_agent", pos_agent)]:
        rho1 = per_episode_lag_autocorr(data, ep_offset, ep_len, lag=1)
        rhoF = per_episode_lag_autocorr(data, ep_offset, ep_len, lag=FRAMESKIP)
        # sort descending to define rho_1 >= rho_2 >= ...
        order = np.argsort(-rho1)
        rho1_sorted = rho1[order]
        # dangerous-regime check on the frameskip spectrum (what the loss sees)
        orderF = np.argsort(-rhoF)
        rhoF_sorted = rhoF[orderF]

        entry = {
            "lag1_rho": rho1.tolist(),
            "lag1_rho_sorted_desc": rho1_sorted.tolist(),
            f"lag{FRAMESKIP}_rho": rhoF.tolist(),
            f"lag{FRAMESKIP}_rho_sorted_desc": rhoF_sorted.tolist(),
        }
        # Check rho_1^2 > rho_2 (the He2 spoiler danger) on both spectra
        def danger(sorted_rho):
            out = []
            for i in range(len(sorted_rho) - 1):
                r1 = sorted_rho[i]
                r2 = sorted_rho[i + 1]
                out.append({
                    "rho_i": float(r1), "rho_next": float(r2),
                    "rho_i_sq": float(r1 ** 2),
                    "dangerous": bool(r1 ** 2 > r2 and r1 > 0 and r2 > 0),
                    "margin": float(r1 ** 2 - r2),
                })
            return out
        entry["lag1_danger"] = danger(rho1_sorted)
        entry[f"lag{FRAMESKIP}_danger"] = danger(rhoF_sorted)
        report["signals"][name] = entry

        print(f"\n--- {name} ({data.shape[1]}D) ---", flush=True)
        print(f"  lag-1 rho (sorted): {np.round(rho1_sorted, 4).tolist()}")
        print(f"  lag-{FRAMESKIP} rho (sorted): {np.round(rhoF_sorted, 4).tolist()}")
        print(f"  lag-1  rho_1^2 vs rho_2: {rho1_sorted[0]**2:.4f} vs {rho1_sorted[1]:.4f}"
              f"  -> {'DANGEROUS (rho_1^2 > rho_2)' if rho1_sorted[0]**2 > rho1_sorted[1] else 'safe'}")
        print(f"  lag-{FRAMESKIP} rho_1^2 vs rho_2: {rhoF_sorted[0]**2:.4f} vs {rhoF_sorted[1]:.4f}"
              f"  -> {'DANGEROUS (rho_1^2 > rho_2)' if rhoF_sorted[0]**2 > rhoF_sorted[1] else 'safe'}")

    with open(os.path.join(OUT_DIR, "autocorr_spectrum.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved {os.path.join(OUT_DIR, 'autocorr_spectrum.json')}", flush=True)
    print(f"Saved state arrays to {STATE_DIR}", flush=True)


if __name__ == "__main__":
    main()
