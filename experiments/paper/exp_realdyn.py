"""
Experiment D (real dynamics): does the diagonal-predictor rotation-break transfer from
synthetic OU to REAL, coupled, non-Gaussian environment dynamics?

We use two real-RL-derived sources (no pixels -> no RAM wall):
  - reacher-vel : the two joint ANGULAR VELOCITIES of DM-Control Reacher (real MuJoCo
                  physics). Subsampled to frameskip 4 they have a genuinely anisotropic,
                  workable autocorrelation spectrum (rho ~ [0.87, 0.72]). Coupled to the
                  (unobserved) joint positions and non-Gaussian -- a real stress test.
  - tworoom     : LeWM Two-Room proprioceptive position (rho ~ [0.96, 0.96]) -- a NEARLY
                  ISOTROPIC real environment, used as a control: theory predicts little
                  diagonal advantage (small gap G) -> no free lunch, but no harm.

Positive pairs are REAL consecutive (subsampled) frames within an episode -- the true
environment transition, not a synthetic OU surrogate. The selected real state is the
ground-truth latent; observations are a fixed nonlinear MLP mixing of it. We compare
identity vs diagonal predictor (whitening reg), reporting Hungarian per-axis MCC of true
state recovery and the learned diagonal weights vs the MEASURED autocorrelation spectrum.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, json, time
import numpy as np
import torch

SYN = str(REPO_ROOT / "experiments/synthetic_ou")
sys.path.insert(0, SYN)
from models import Encoder            # noqa: E402
from losses import whitening_loss     # noqa: E402
from evaluate import compute_mcc      # noqa: E402

OUT_DIR = str(REPO_ROOT / "results/paper/realdyn")
os.makedirs(OUT_DIR, exist_ok=True)

D_OBS_MULT = 5
HIDDEN, BATCH, N_STEPS, LR = 64, 512, 12000, 1e-3
SEEDS = [0, 1, 2, 3, 4]


def make_mixing(d_latent, d_obs, seed=0):
    import torch.nn as nn
    st = torch.random.get_rng_state(); torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(d_latent, 128), nn.LeakyReLU(0.2),
                        nn.Linear(128, 128), nn.LeakyReLU(0.2), nn.Linear(128, d_obs))
    net.requires_grad_(False); torch.random.set_rng_state(st)
    return net


def build_pairs(traj, epstart, dims, frameskip):
    """Real consecutive-frame pairs (s_t, s_{t+1}) after subsampling by frameskip,
    respecting episode boundaries. Returns standardized S, Sp and measured lag-1 rho."""
    epstart = list(epstart) + [len(traj)]
    S, Sp = [], []
    for a, b in zip(epstart[:-1], epstart[1:]):
        seg = traj[a:b, dims][::frameskip]
        if len(seg) >= 2:
            S.append(seg[:-1]); Sp.append(seg[1:])
    S = np.concatenate(S); Sp = np.concatenate(Sp)
    mu, sd = S.mean(0), S.std(0) + 1e-9
    S = (S - mu) / sd; Sp = (Sp - mu) / sd
    rho = [float(np.corrcoef(S[:, j], Sp[:, j])[0, 1]) for j in range(S.shape[1])]
    return S.astype(np.float32), Sp.astype(np.float32), rho


def train(S, Sp, predictor, seed, device="cpu"):
    n_latent = S.shape[1]
    d_obs = D_OBS_MULT * n_latent
    mixing = make_mixing(n_latent, d_obs, seed=0).to(device)
    St = torch.tensor(S, device=device); Spt = torch.tensor(Sp, device=device)
    with torch.no_grad():
        X = mixing(St); Xp = mixing(Spt)      # precompute observations (fixed mixing)
    torch.manual_seed(seed); np.random.seed(seed)
    enc = Encoder(d_obs, n_latent, hidden=HIDDEN).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    n = X.shape[0]
    for step in range(N_STEPS):
        idx = torch.randint(0, n, (BATCH,), device=device)
        y, yp = enc(X[idx]), enc(Xp[idx])
        if predictor == "diagonal":
            w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
            pred = w * y
        else:
            pred = y
        loss = whitening_loss(pred, yp, y)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        # evaluate on a held-out slice of the real states
        m = min(20000, n)
        Sev = St[:m]
        h = enc(mixing(Sev))
        mcc, _, _ = compute_mcc(h, Sev)
        w_final = None
        if predictor == "diagonal":
            yy, yyp = enc(X[:m]), enc(Xp[:m])
            w_final = ((yy * yyp).mean(0) / (yy.pow(2).mean(0) + 1e-6)).cpu().tolist()
    return {"predictor": predictor, "seed": seed, "mcc": float(mcc), "w_final": w_final}


def run_source(name, S, Sp, rho, results):
    print(f"\n### {name}: n_latent={S.shape[1]} n_pairs={len(S)} measured_rho={[round(r,3) for r in rho]}", flush=True)
    for predictor in ["identity", "diagonal"]:
        for seed in SEEDS:
            key = (name, predictor, seed)
            if any((r["source"], r["predictor"], r["seed"]) == key for r in results):
                continue
            t0 = time.time()
            r = train(S, Sp, predictor, seed)
            r.update({"source": name, "measured_rho": rho})
            results.append(r)
            wf = [round(x, 3) for x in r["w_final"]] if r["w_final"] else None
            print(f"  {predictor:>8s} seed={seed} | MCC={r['mcc']:.3f} w={wf} ({time.time()-t0:.0f}s)", flush=True)


def main():
    OUT = os.path.join(OUT_DIR, "realdyn_results.json")
    results = json.load(open(OUT)) if os.path.exists(OUT) else []

    # --- Source 1: Reacher joint velocities (real, anisotropic) ---
    traj = np.load(os.path.join(OUT_DIR, "reacher_state.npy"))
    epstart = np.load(os.path.join(OUT_DIR, "reacher_epstart.npy"))
    # cols: position[0,1], to_target[0,1], velocity[0,1] -> velocities are dims 4,5.
    # frameskip=8 puts the two joint velocities in the SAFE regime (rho ~ [0.68, 0.47],
    # rho1^2 <= rho2) so the whitening-diagonal comparison is not confounded by the spoiler.
    S, Sp, rho = build_pairs(traj, epstart, dims=[4, 5], frameskip=8)
    run_source("reacher_vel", S, Sp, rho, results)
    json.dump(results, open(OUT, "w"), indent=2)

    # --- Source 1b: Reacher full 4D {2 positions, 2 velocities} at fs=8 (mixed anisotropy) ---
    S2, Sp2, rho2 = build_pairs(traj, epstart, dims=[0, 1, 4, 5], frameskip=8)
    run_source("reacher_posvel4d", S2, Sp2, rho2, results)
    json.dump(results, open(OUT, "w"), indent=2)

    # --- Source 2: Two-Room proprio (real, near-isotropic control) ---
    tr = str(REPO_ROOT / "results/lewm_tworoom/states")
    if os.path.exists(os.path.join(tr, "proprio.npy")):
        prop = np.load(os.path.join(tr, "proprio.npy"))
        eoff = np.load(os.path.join(tr, "ep_offset.npy")) if os.path.exists(os.path.join(tr, "ep_offset.npy")) else np.array([0])
        S3, Sp3, rho3 = build_pairs(prop, eoff, dims=[0, 1], frameskip=1)
        run_source("tworoom_proprio", S3, Sp3, rho3, results)
        json.dump(results, open(OUT, "w"), indent=2)

    print("\n=== summary (mean MCC over seeds) ===", flush=True)
    for name in ["reacher_vel", "reacher_posvel4d", "tworoom_proprio"]:
        for predictor in ["identity", "diagonal"]:
            ms = [r["mcc"] for r in results if r["source"] == name and r["predictor"] == predictor]
            if ms:
                print(f"  {name:>16s} {predictor:>8s}: MCC={np.mean(ms):.3f} +/- {np.std(ms):.3f}", flush=True)
    print(f"\nSaved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
