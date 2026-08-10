"""Adapt the prerendered OU reacher data into the layout train_cell.py reads.

Cell-I is the OU puppet: z is drawn as standard normal joint angles, the image
is a deterministic render of z alone (the target dot is pinned, so it carries no
variance), and z_tp1 = rho * z_t + sqrt(1 - rho^2) eps. Every premise the theory
asks for therefore holds BY CONSTRUCTION: Gaussian marginals, anisotropic AR(1)
dynamics, and, unlike Cell-III, no unmodeled slow content anywhere in the scene,
because the scene is a function of the factors and nothing else.

Running it through train_cell.py rather than the upstream runner is the point:
Cell-I then carries the same conditioned gate, the same per-epoch trace, the
same saved embeddings and the same w spectrum as Cell-II and Cell-III, so the
three cells are directly comparable. Upstream's reacher_diag.yaml stays as the
provenance record of the original config.

The prerender writes  <root>/ou/rho=A,B/{z_t,z_tp1,img_t,img_tp1,img_mean,img_std}
and <root>/eval/{z,img}, which is exactly train_cell.py's train/ and eval/ up to
the directory names, so this links rather than copies (the OU set is ~2.5 GB) and
writes the meta.json that train_cell.py requires.

The ladder is ANALYTIC here, not measured: under a per-coordinate OU, mode
He_m(z_i) decays at rho_i^m and He_11(z_i, z_j) at rho_i * rho_j. That is a
property of the generating process, not an OU extrapolation from data, so
Step 0.9's warning about the OU power law being unreliable does not apply.

    python prepare_cellI.py                          # defaults to $AP_DATA
    python prepare_cellI.py --rho 0.70,0.50
"""
import argparse
import itertools
import json
import os

import numpy as np

TRAIN_FILES = ["z_t.npy", "z_tp1.npy", "img_t.npy", "img_tp1.npy",
               "img_mean.npy", "img_std.npy"]
EVAL_FILES = ["z.npy", "img.npy"]


def analytic_ladder(rho, factors):
    """Every competitor mode's decay rate, in closed form."""
    ladder = {f: float(r) for f, r in zip(factors, rho)}
    for i, f in enumerate(factors):
        ladder[f"He2({f})"] = float(rho[i] ** 2)
    for i, j in itertools.combinations(range(len(factors)), 2):
        ladder[f"He11({factors[i]},{factors[j]})"] = float(rho[i] * rho[j])
    return dict(sorted(ladder.items(), key=lambda kv: -kv[1]))


def main():
    data = os.environ.get("AP_DATA", "/scratch/data")
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.path.join(data, "reacher"))
    p.add_argument("--rho", default="0.70,0.50")
    p.add_argument("--out", default=os.path.join(data, "cellI"))
    p.add_argument("--factors", default="shoulder,wrist")
    p.add_argument("--tag", default="I",
                   help="cell tag written to meta.json (I, or IF for the "
                        "frontier spectrum) so run names cannot collide")
    args = p.parse_args()

    rho = [float(x) for x in args.rho.split(",")]
    factors = args.factors.split(",")
    assert len(rho) == len(factors), "--rho and --factors must have equal length"

    label = "rho=" + ",".join(f"{r:.2f}" for r in rho)
    src_train = os.path.join(args.data_root, "ou", label)
    src_eval = os.path.join(args.data_root, "eval")
    for d, files in [(src_train, TRAIN_FILES), (src_eval, EVAL_FILES)]:
        missing = [f for f in files if not os.path.exists(os.path.join(d, f))]
        if missing:
            raise SystemExit(f"missing in {d}: {missing}\n"
                             f"run prerender.py first (modes: ou, eval)")

    os.makedirs(args.out, exist_ok=True)
    for name, src in [("train", src_train), ("eval", src_eval)]:
        dst = os.path.join(args.out, name)
        if os.path.islink(dst) or os.path.exists(dst):
            os.remove(dst) if os.path.islink(dst) else None
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)

    n_train = len(np.load(os.path.join(src_train, "z_t.npy"), mmap_mode="r"))
    n_eval = len(np.load(os.path.join(src_eval, "z.npy"), mmap_mode="r"))
    ladder = analytic_ladder(rho, factors)

    # The invasion criterion: every competitor must decay FASTER than the
    # fastest true factor, or it can outbid that factor for a slot.
    rho_fastest = min(rho)
    competitors = {k: v for k, v in ladder.items() if k not in factors}
    open_rungs = [k for k, v in competitors.items() if v >= rho_fastest]
    top_competitor = max(competitors.values())
    margin = rho_fastest - top_competitor

    meta = dict(cell=args.tag, domain="reacher", task="ou_puppet", type="ou",
                rho=rho, factors=factors, delta=1, target_pinned=True,
                n_train_pairs=int(n_train), n_eval=int(n_eval),
                ladder=ladder, ladder_kind="analytic",
                rho_fastest=float(rho_fastest), open_rungs=open_rungs,
                margin=float(margin),
                source_train=src_train, source_eval=src_eval)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    print(f"[cellI] {args.out}  ({n_train} train pairs, {n_eval} eval frames)")
    print(f"[cellI] factors {factors} at rho {rho}")
    print("[cellI] analytic ladder:")
    for k, v in ladder.items():
        tag = "  <- FACTOR" if k in factors else ""
        print(f"         {k:<28} {v:.4f}{tag}")
    print(f"[cellI] fastest factor {rho_fastest:.4f} vs top competitor "
          f"{top_competitor:.4f}  ->  margin {margin:+.4f}")
    if open_rungs:
        print(f"[cellI] OPEN RUNGS: {open_rungs}  (boundary cell, monitor He2)")
    elif margin < 0.05:
        print(f"[cellI] safe but THIN: the He2 tower sits {margin:.3f} below the "
              f"fastest factor.\n"
              f"        rho1^2 = {rho[0]**2:.3f} against rho2 = {rho[1]:.3f} is the "
              f"sharp boundary of the tower analysis.\n"
              f"        Widen it by lowering rho1 (safe window is "
              f"rho2 < rho1 < sqrt(rho2) = {np.sqrt(rho[1]):.3f}).")
    else:
        print("[cellI] clean: all competitors decay faster than every factor.")


if __name__ == "__main__":
    main()
