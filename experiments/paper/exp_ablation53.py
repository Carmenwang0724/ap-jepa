"""Section 5.3 ablations: why each component has to be what it is.

Registered purpose (meeting 2026-08-16): engineering reviewers require an
ablation study regardless of theory. Three axes named in the meeting, plus one
zero-cost reuse:

  A. Predictor structure   isotropic-fitted / group-tied / diagonal / dense.
     The load-bearing prediction: recovery is NON-MONOTONE in flexibility and
     peaks at diagonal. A dense predictor has strictly more capacity and
     strictly less identifiability, because W P W^T reintroduces the rotation
     freedom the diagonal form removes. Isotropic-fitted stays rotation-blind
     (one shared coefficient cannot prefer a frame); group-tied identifies
     BETWEEN groups but not within, landing between the two.
  B. Regularizer           whitening / gaussianity (cov+kurt) / SIGReg-additive,
     diagonal arm fixed. On this clean mixing all three should recover axes;
     the separation between them is the harmonic-exposure story, which lives in
     the PIXEL cells (whitening admits the pre-registered He2 invader 5/5,
     SIGReg holds it at background) and is cited alongside this table.
  C. Coefficients          closed-form batch least squares (ours) vs learned
     nn.Parameter. Prediction: similar endpoints; the learned gain tracks rho
     more slowly. Either way is reported.
  D. Latent width          d=n vs d>n is NOT run here: the cheetah d=3 vs d=8
     sweeps already measure it (seats change, ranking does not) and are cited.

Setup mirrors the certified synthetic protocol (exp_downstream): OU latents,
frozen random-MLP mixing to d_obs=10, whitening loss at the baked 1:25 ratio,
Adam 1e-3, batch 512, 12k steps, MCC/single/probe on 20k fresh states.
n=4 with the certified safe spectrum linspace(0.70,0.50,4); O(4) null 0.774.

    python exp_ablation53.py --steps 12000 --seeds 0 1 2 3 4
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SYN = os.path.abspath(os.path.join(HERE, "..", "synthetic_ou"))
sys.path.insert(0, SYN)
for _c in [os.path.join(HERE, "..", "..", "third_party", "lejepa-id", "experiments")]:
    if os.path.isdir(os.path.join(_c, "lejepa_id")):
        sys.path.insert(0, os.path.abspath(_c))
from data import MixingFunction                      # noqa: E402
from models import Encoder                           # noqa: E402
from losses import whitening_loss, gaussianity_loss  # noqa: E402
from lejepa_id.losses import SIGReg                  # noqa: E402
from sklearn.linear_model import LinearRegression    # noqa: E402
from scipy.optimize import linear_sum_assignment     # noqa: E402

# n=4 spectrum, SECOND correction (AUDIT 2026-08-17, retracting the first):
# not a "safe-regime" spectrum, but exp_ndim's/tab:main's own CERTIFIED
# whitening recipe (same pred:cov=1:25 weighting), extended by reusing its
# proven big-gap pair twice. Proposition (dangerous-regime spoiler) does NOT
# make rho1^2>rho2 an automatic failure: above the naive threshold, the axis
# map is STILL the global optimum whenever w2/w1 < tau(rho) (Proposition,
# safe regime and conditional rigidity), and tab:main's own [0.95,0.50] row
# is in exactly that nominally-"dangerous", empirically-fine zone at MCC
# 0.983 -- the failure mode is conditional on the WEIGHTING, not the
# spectrum alone, which the first correction's causal claim overstated.
# The prior fix (linspace(0.70,0.50,4), gaps ~0.067) was safe by the naive
# check but near-isotropic, and the paper's own text says the advantage
# "vanishes at isotropy": that spectrum could not show a structural effect
# regardless of regime. This one mirrors the ONE spectrum already certified
# to produce a large, clean signal.
# Pre-run refinement of the third correction (no run of [0.95,0.50,0.45,0.10]
# ever executed): that draft placed factors 1 and 2 at 0.50 vs 0.45, a 0.05
# near-tie ACROSS the group boundary, confounding exactly the group-tied vs
# diagonal comparison the table exists to make. Uniform large gaps instead:
# 0.25 everywhere, inside tab:main's demonstrated signal range (its 0.20-0.30
# gap rows give diagonal MCC 0.877-0.974 vs identity ~0.83).
RHO = [0.95, 0.70, 0.45, 0.20]
GROUPS = [(0, 1), (2, 3)]  # within-group and across-group gaps all 0.25
D_OBS, HIDDEN, BATCH, LR = 10, 64, 512, 1e-3
N_EVAL = 20000
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "results", "paper", "ablation53"))

ARMS = [  # (name, predictor, regularizer)
    ("struct_isotropic", "isotropic", "whitening"),
    ("struct_grouptied", "group",     "whitening"),
    ("struct_diagonal",  "diagonal",  "whitening"),   # shared row for A and C
    ("struct_dense",     "dense",     "whitening"),
    ("reg_gaussianity",  "diagonal",  "gauss"),
    ("reg_sigreg",       "diagonal",  "sigreg"),
    ("coef_learned",     "learned",   "whitening"),
]


def predict(y, yp, kind, learned_w=None):
    if kind == "isotropic":
        w = (y * yp).mean() / (y.pow(2).mean() + 1e-6)
        return w * y
    if kind == "group":
        pred = torch.empty_like(y)
        for g in GROUPS:
            idx = list(g)
            w = (y[:, idx] * yp[:, idx]).mean() / (y[:, idx].pow(2).mean() + 1e-6)
            pred[:, idx] = w * y[:, idx]
        return pred
    if kind == "diagonal":
        w = (y * yp).mean(0) / (y.pow(2).mean(0) + 1e-6)
        return w * y
    if kind == "dense":
        B = y.shape[0]
        G = y.T @ y / B + 1e-3 * torch.eye(y.shape[1], device=y.device)
        C = y.T @ yp / B
        return y @ torch.linalg.solve(G, C)
    if kind == "learned":
        return learned_w * y
    raise ValueError(kind)


def mcc(h, z):
    hs = (h - h.mean(0)) / (h.std(0) + 1e-8)
    zs = (z - z.mean(0)) / (z.std(0) + 1e-8)
    C = np.abs(hs.T @ zs) / len(h)
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].mean())


def single_mean(h, z):
    best = []
    for k in range(z.shape[1]):
        best.append(max(LinearRegression().fit(h[:, j:j + 1], z[:, k])
                        .score(h[:, j:j + 1], z[:, k]) for j in range(h.shape[1])))
    return float(np.mean(best))


def probe_mean(h, z):
    return float(np.mean([LinearRegression().fit(h, z[:, k]).score(h, z[:, k])
                          for k in range(z.shape[1])]))


def run(arm, pred_kind, reg_kind, seed, steps, device, cosine=False):
    torch.manual_seed(seed)
    n = len(RHO)
    g = MixingFunction(n, D_OBS, seed=100 + seed).to(device)
    enc = Encoder(D_OBS, n, hidden=HIDDEN).to(device)
    params = list(enc.parameters())
    learned_w = None
    if pred_kind == "learned":
        learned_w = torch.nn.Parameter(torch.ones(n, device=device))
        params.append(learned_w)
    opt = torch.optim.Adam(params, lr=LR)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
             if cosine else None)
    sig = SIGReg(n_slices=256).to(device) if reg_kind == "sigreg" else None
    rho = torch.tensor(RHO, dtype=torch.float32, device=device)
    noise = torch.sqrt(1 - rho ** 2)

    for t in range(steps):
        z = torch.randn(BATCH, n, device=device)
        zp = rho * z + noise * torch.randn(BATCH, n, device=device)
        with torch.no_grad():
            x, xp = g(z), g(zp)
        y, yp = enc(x), enc(xp)
        pred = predict(y, yp, pred_kind, learned_w)
        if reg_kind == "whitening":
            loss = whitening_loss(pred, yp, y)
        elif reg_kind == "gauss":
            loss = gaussianity_loss(pred, yp, y)
        else:  # sigreg, additive at the cov term's own weight for scale parity
            loss = torch.nn.functional.mse_loss(pred, yp) \
                 + 25.0 * sig(torch.stack([y, yp]))
        opt.zero_grad(); loss.backward(); opt.step()
        if sched is not None:
            sched.step()

    with torch.no_grad():
        z = torch.randn(N_EVAL, n, device=device)
        h = enc(g(z)).cpu().numpy()
    z = z.cpu().numpy()
    out = dict(arm=arm, predictor=pred_kind, reg=reg_kind, seed=seed,
               mcc=mcc(h, z), single=single_mean(h, z), probe=probe_mean(h, z),
               rho=RHO, steps=steps, cosine=cosine, null_o4=0.774)
    if pred_kind == "learned":
        out["w_final"] = learned_w.detach().cpu().tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)  # matches exp_ndim's certified n=4 budget
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--arms", nargs="+", default=[a[0] for a in ARMS])
    ap.add_argument("--cosine", action="store_true",
                    help="anneal the LR to zero over the budget, matching the "
                         "pixel cells' train_cell recipe; freezes the "
                         "representation near its peak instead of grinding "
                         "past it (the constant-LR 45k run reproduced the "
                         "pixel erosion on the fast factors)")
    args = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "ablation53.jsonl")
    # Resume keys on (arm, seed, rho, steps): a bare (arm, seed) key would
    # silently accept stale results from a run at a DIFFERENT spectrum or
    # budget as "done" -- exactly what happened when this file's RHO was
    # corrected (AUDIT 2026-08-17) but the box still held the old jsonl.
    sig = (tuple(round(x, 6) for x in RHO), args.steps, bool(args.cosine))
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                r_sig = (tuple(round(x, 6) for x in r.get("rho", [])),
                         r.get("steps", args.steps), bool(r.get("cosine", False)))
                if r_sig == sig:
                    done.add((r["arm"], r["seed"]))
    for (arm, pk, rk), seed in itertools.product(
            [a for a in ARMS if a[0] in args.arms], args.seeds):
        if (arm, seed) in done:
            print(f"[skip] {arm} seed={seed}")
            continue
        r = run(arm, pk, rk, seed, args.steps, device, cosine=args.cosine)
        with open(path, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"[done] {arm} seed={seed}  mcc={r['mcc']:.3f} "
              f"single={r['single']:.3f} probe={r['probe']:.3f}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
