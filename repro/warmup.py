"""
Track 1 warm-up: reproduce LeJEPA's linear identifiability on the 2D toy.

Faithful reproduce-first: this is only a DRIVER. All the science (objective,
OU world, mixing, encoder, metrics) is imported UNCHANGED from the upstream
`lejepa_id` library (klindtlab/lejepa-identifiability). We just wrap it to
produce the two warm-up curves we care about:

  mode=alpha : R²(h->z) vs generalized-normal shape alpha
               -> linear identifiability should PEAK at alpha=2 (Gaussian).
               This is the "R²-peaks-at-Gaussian" headline reproduction.

  mode=rho   : recovery error (procrustes_mse) + the Thm-5.3 approx_bound,
               swept over OU correlation rho. Probes the 1/[rho(1-rho)] regime
               (their metric already exposes spectral_gap = 2*rho*(1-rho)).

Everything runs on CPU (N=2 is tiny; CPU is also safer than MPS for lstsq).

Usage (from this repro/ directory, with the venv python):
  python warmup.py --mode smoke
  python warmup.py --mode alpha --steps 6000 --seeds 1337,1338
  python warmup.py --mode rho   --steps 6000 --seeds 1337,1338
"""
import sys, os, json, argparse, time
import numpy as np
import torch

# --- make the upstream library importable ------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.join(HERE, "..", "upstream", "experiments")
sys.path.insert(0, UP)

from lejepa_id.data import sample_latents          # noqa: E402
from lejepa_id.mixing import MIXINGS_2D            # noqa: E402
from lejepa_id.models import make_mlp_encoder      # noqa: E402
from lejepa_id.engine import train_and_evaluate    # noqa: E402

DEVICE = "cpu"
N = 2
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

# metrics we pull from the upstream eval log (last periodic eval = final)
KEYS = ("r2_hz", "r2_zh", "orth_err", "procrustes_mse",
        "approx_bound", "D_bound", "delta", "epsilon", "L_h", "trace_cov")


def run_one(*, source_dist, alpha, rho, steps, seed, lamb=1e-3, mixing="spiral"):
    """One training run. Returns a dict of final metrics + the r2_hz curve."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    mix_fn = MIXINGS_2D[mixing]
    encoder = make_mlp_encoder(N, hidden=256, device=DEVICE)
    z_eval = sample_latents(10000, N, dist=source_dist, device=DEVICE, alpha=alpha)
    t0 = time.time()
    _, log = train_and_evaluate(
        encoder, mix_fn, N=N, rho=rho, lamb=lamb, mode="lejepa",
        source_dist=source_dist, source_alpha=alpha,
        steps=steps, batch_size=256, lr=3e-3, z_eval=z_eval,
        log_every=max(steps // 20, 50), device=DEVICE,
    )
    out = {k: log[k][-1] for k in KEYS}
    out.update(source_dist=source_dist, alpha=alpha, rho=rho,
               steps=steps, seed=seed, wall_s=round(time.time() - t0, 1))
    out["_r2hz_curve"] = log["r2_hz"]
    out["_steps_curve"] = log["step"]
    return out


def _agg(rows, by_key, val_key):
    """mean/std of val_key grouped by by_key, ordered by by_key."""
    groups = {}
    for r in rows:
        groups.setdefault(r[by_key], []).append(r[val_key])
    xs = sorted(groups)
    means = [float(np.mean(groups[x])) for x in xs]
    stds = [float(np.std(groups[x])) for x in xs]
    return xs, means, stds


def mode_smoke(args):
    """Quick end-to-end check: Gaussian source, spiral mixing, short run."""
    print(">> SMOKE: gaussian / spiral / lejepa, 800 steps, cpu")
    r = run_one(source_dist="gaussian", alpha=None, rho=0.95, steps=800, seed=1337)
    print(f"   wall={r['wall_s']}s  R2(h->z)={r['r2_hz']:.4f}  "
          f"orth_err={r['orth_err']:.4f}  procrustes_mse={r['procrustes_mse']:.4f}")
    print("   R2(h->z) curve:", [round(v, 3) for v in r["_r2hz_curve"]])
    ok = r["r2_hz"] > 0.8
    print("   PIPELINE OK" if ok else "   WARNING: r2_hz low for a smoke run (try more steps)")
    return r


def mode_alpha(args):
    """R²(h->z) vs gennorm alpha. Expect peak at alpha=2 (Gaussian)."""
    alphas = [0.5, 1.0, 2.0, 4.0, 8.0]
    rows = []
    for a in alphas:
        for s in args.seeds:
            r = run_one(source_dist="gennorm", alpha=a, rho=0.95,
                        steps=args.steps, seed=s)
            print(f"[alpha={a:>4}] seed={s} R2(h->z)={r['r2_hz']:.4f} "
                  f"orth={r['orth_err']:.4f} ({r['wall_s']}s)")
            rows.append(r)
    xs, m, sd = _agg(rows, "alpha", "r2_hz")
    print("\n  alpha :", xs)
    print("  R2hz  :", [round(v, 4) for v in m])
    peak = xs[int(np.argmax(m))]
    print(f"  --> peak R2(h->z) at alpha={peak}  (theory predicts 2.0)")
    _save("alpha", rows, {"alphas": xs, "r2hz_mean": m, "r2hz_std": sd})
    _try_plot_alpha(xs, m, sd)
    return rows


def mode_rho(args):
    """Recovery error + approx_bound vs OU rho (Gaussian source)."""
    rhos = [0.5, 0.7, 0.85, 0.95, 0.99]
    rows = []
    for rho in rhos:
        for s in args.seeds:
            r = run_one(source_dist="gaussian", alpha=None, rho=rho,
                        steps=args.steps, seed=s)
            print(f"[rho={rho:>4}] seed={s} procrustes_mse={r['procrustes_mse']:.4e} "
                  f"approx_bound={r['approx_bound']:.4e} R2(h->z)={r['r2_hz']:.4f}")
            rows.append(r)
    xs, mp, sp = _agg(rows, "rho", "procrustes_mse")
    _, mb, sb = _agg(rows, "rho", "approx_bound")
    print("\n  rho           :", xs)
    print("  procrustes_mse:", [f"{v:.2e}" for v in mp])
    print("  approx_bound  :", [f"{v:.2e}" for v in mb])
    _save("rho", rows, {"rhos": xs, "procrustes_mean": mp, "bound_mean": mb})
    _try_plot_rho(xs, mp, mb)
    return rows


def _save(tag, rows, summary):
    light = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    path = os.path.join(RESULTS, f"warmup_{tag}.json")
    with open(path, "w") as f:
        json.dump({"summary": summary, "runs": light}, f, indent=2)
    print(f"  saved {path}")


def _try_plot_alpha(xs, m, sd):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(5, 3.2))
        plt.errorbar(xs, m, yerr=sd, marker="o", capsize=3)
        plt.axvline(2.0, ls="--", c="gray", lw=1, label="Gaussian (alpha=2)")
        plt.xscale("log", base=2)
        plt.xlabel("gennorm shape alpha"); plt.ylabel("R²(h->z)")
        plt.title("Linear identifiability peaks at Gaussian")
        plt.legend(); plt.tight_layout()
        p = os.path.join(RESULTS, "warmup_alpha.png"); plt.savefig(p, dpi=130)
        print(f"  saved {p}")
    except Exception as e:
        print(f"  (plot skipped: {e})")


def _try_plot_rho(xs, mp, mb):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
        ax[0].plot(xs, mp, marker="o"); ax[0].set_xlabel("rho")
        ax[0].set_ylabel("procrustes_mse"); ax[0].set_title("recovery error")
        ax[1].plot(xs, mb, marker="o", c="C1"); ax[1].set_xlabel("rho")
        ax[1].set_ylabel("approx_bound (Thm 5.3)"); ax[1].set_title("1/[rho(1-rho)] regime")
        plt.tight_layout()
        p = os.path.join(RESULTS, "warmup_rho.png"); plt.savefig(p, dpi=130)
        print(f"  saved {p}")
    except Exception as e:
        print(f"  (plot skipped: {e})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "alpha", "rho"], required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--seeds", type=str, default="1337",
                   help="comma-separated, e.g. 1337,1338")
    args = p.parse_args()
    args.seeds = [int(s) for s in args.seeds.split(",")]
    print(f"device={DEVICE}  torch={torch.__version__}  mode={args.mode}")
    {"smoke": mode_smoke, "alpha": mode_alpha, "rho": mode_rho}[args.mode](args)


if __name__ == "__main__":
    main()
