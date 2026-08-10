"""
Generate trajectory pixel-pair datasets for Cell-II (Reacher) and Cell-III (Cheetah).

Replaces the unverified LeWM SAC h5 dependency: pairs are generated under OUR
pinned exploration policy, the same one every Step-0/0.75/0.9 spectral
certification used (a <- 0.9 a + 0.6 sqrt(1-0.9^2) N(0,1), clipped to the action
spec; burn-in 100 steps). The measured spectra that fixed delta and the factor
sets are properties of environment x policy, so training data must come from the
SAME policy or the certification does not transfer (step0 Insight 4; confirmed
across papers by the Klindt-SAC comparison, Insight 22).

Cells:
  II   reacher  delta=56  z = [wrist, shoulder_cos, shoulder_sin]        n=3
  III  cheetah  delta=11  z = [bthigh, bshin, ffoot]  (leg-joint respec)   n=3

Pairs are frames (t, t+delta) with start hop chosen so that t and t+delta land
on the same render grid (hop | delta), so ~1.06 renders per pair instead of 2.
Held-out EPISODES (not frames) form the eval set: eval frames must be
distributionally independent of training pairs.

Output layout (train_cell.py reads this):
  <out>/train/{z_t, z_tp1, img_t, img_tp1, img_mean, img_std}.npy
  <out>/eval/{z, img}.npy
  <out>/meta.json

Rendering is the CPU bottleneck (one physics.render per frame). --workers shards
episodes across processes, each with its own MuJoCo context. On a headless Linux
node run with MUJOCO_GL=egl.

Full-scale defaults per condition: 850 train episodes x 1000 steps -> ~100k
pairs, 32 eval episodes -> ~4k eval frames, ~2.5 GB uint8 on disk.

Smoke (laptop):
  python gen_traj_data.py --cell II --episodes 3 --eval-episodes 1 --steps 200 \
      --out /tmp/smoke_cellII --workers 1
"""
import argparse
import json
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "glfw")
else:
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

IMG_SIZE = 64
BURN_IN = 100
POLICY_RHO, POLICY_SIG = 0.9, 0.6      # pinned exploration policy (Step 0)

CELLS = {
    "II": dict(domain="reacher", task="hard", delta=56, hop=8,
               factors=["wrist", "shoulder_cos", "shoulder_sin"],
               camera_id=0),
    # Cell-III RESPEC (2026-08-07). The original quartet {rootz, rooty, bthigh,
    # fthigh} died on measurement: rooty has kurtosis 76-128 under the pinned
    # policy (rare tumbles outlast any stride, so rooty^2 encodes "mid-tumble"
    # with ACF 0.995), and the full ladder had six open rungs with harmonics in
    # the top two slots. Root DOFs are free-floating and heavy-tailed; leg
    # joints are limit-stopped hinges with |kurt| < 1 (Gaussian, so they also
    # satisfy the theory's premises and do not fight SIGReg's marginal target).
    # sweep_cheetah.py over all bounded factors x strides selected this triple:
    # margin +0.067 (CLEAN, all harmonics below the fastest factor - unlike
    # Cell-II's boundary -0.061), min_gap 0.086 (>= 0.08, no subspace
    # concession needed). Note: the sweep's fastest-rho >= 0.35 gate was set
    # stricter than Cell-II's own certified spectrum (fastest 0.234), so 0.249
    # here is admitted on the Cell-II precedent, recorded openly.
    "III": dict(domain="cheetah", task="run", delta=11, hop=11,
                factors=["bthigh", "bshin", "ffoot"],
                camera_id=0),
    # IIIP = Cell-III with a PLAIN FLOOR (registered 2026-08-10). The tracking
    # camera erases rootx the COORDINATE, but the checkered ground scrolls with
    # it, so rootx mod the tile length stays visible, ultra-slow (rootx is a
    # random walk under the pinned policy), and the d=8 slot audit measured it
    # occupying 42/120 slots (rootx_phase full-h probe up to 0.72, per-slot
    # |corr| up to 0.78, best tile L=2.0): the single largest occupier class,
    # ahead of rootz. Untexturing the floor removes it, the same legitimacy
    # class as the target pin above: an unmodeled VISIBLE DOF the camera design
    # already intends to erase. With it gone the visible state is exactly the 8
    # remaining qpos DOFs, matching d_latent=8 seat for seat.
    "IIIP": dict(domain="cheetah", task="run", delta=11, hop=11,
                 factors=["bthigh", "bshin", "ffoot"],
                 camera_id=0, plain_floor=True),
}


def extract_factors(cell, qpos):
    """Cell factor vector from physics qpos (same defs as step0_spectrum.py)."""
    if cell == "II":
        # reacher qpos = [shoulder, wrist]; shoulder unbounded -> cos/sin
        return np.array([qpos[1], np.cos(qpos[0]), np.sin(qpos[0])], np.float32)
    # cheetah qpos = [rootx, rootz, rooty, bthigh, bshin, bfoot, fthigh, fshin, ffoot]
    return np.array([qpos[3], qpos[4], qpos[8]], np.float32)


def run_episode(args):
    """One episode: pinned policy, render frames on the hop grid, return
    (frames uint8 (F,3,H,W), factors (F,n), grid_indices)."""
    cell, ep_seed, steps, mode = args
    from dm_control import suite
    spec_cell = CELLS[cell]
    env = suite.load(spec_cell["domain"], spec_cell["task"],
                     task_kwargs={"random": ep_seed})
    spec = env.action_spec()
    rng = np.random.default_rng(ep_seed)
    a = np.zeros(spec.shape)
    hop = spec_cell["hop"] if mode == "train" else max(spec_cell["hop"], 16)

    env.reset()
    if spec_cell["domain"] == "reacher":
        # Pin the target dot to Klindt's constant (prerender.py TARGET).
        # reacher "hard" randomizes the target per episode and the dot is
        # VISIBLE: an episode-constant pixel factor with ACF exactly 1 at any
        # stride, i.e. the slowest mode in the entire scene. The first pixel
        # pilot collapsed onto it (pred -> 1e-4, probe R2 -> 0.01, all arms):
        # the encoder spent its slots on target coordinates and encoded no
        # joint angle at all. The puppet cell inherits this pin from
        # prerender.py; the trajectory generator must apply it too. General
        # lesson recorded in meta: the slowness competition runs over ALL
        # VISIBLE state, not just the chosen z, so every visible
        # episode-constant nuisance must be pinned or it wins.
        env.physics.named.model.geom_pos['target', :2] = (0.1, 0.1)
    if spec_cell.get("plain_floor"):
        # See the IIIP entry in CELLS for the audit numbers behind this.
        # Detaching the texture leaves the material's flat rgba, so the ground
        # renders uniform and rootx carries no pixel signature at all.
        try:
            env.physics.named.model.mat_texid['grid'] = -1
        except KeyError:
            for name in env.physics.named.model.mat_texid.axes.row.names:
                if 'grid' in name or 'ground' in name or 'floor' in name:
                    env.physics.named.model.mat_texid[name] = -1
    frames, facs = [], []
    for t in range(BURN_IN + steps):
        a = POLICY_RHO * a + POLICY_SIG * np.sqrt(1 - POLICY_RHO ** 2) \
            * rng.standard_normal(spec.shape)
        ts = env.step(np.clip(a, spec.minimum, spec.maximum))
        if t >= BURN_IN and (t - BURN_IN) % hop == 0:
            img = env.physics.render(IMG_SIZE, IMG_SIZE,
                                     camera_id=spec_cell["camera_id"])
            frames.append(np.transpose(img, (2, 0, 1)))          # (3,H,W)
            facs.append(extract_factors(cell, env.physics.data.qpos.copy()))
        if ts.last():
            break
    return (np.asarray(frames, np.uint8), np.asarray(facs, np.float32), hop)


def build(cell, n_train_ep, n_eval_ep, steps, out, workers, base_seed):
    spec_cell = CELLS[cell]
    delta, hop = spec_cell["delta"], spec_cell["hop"]
    assert delta % hop == 0, "hop must divide delta so pairs share the render grid"
    os.makedirs(os.path.join(out, "train"), exist_ok=True)
    os.makedirs(os.path.join(out, "eval"), exist_ok=True)

    jobs = [(cell, base_seed + i, steps, "train") for i in range(n_train_ep)] + \
           [(cell, base_seed + 100_000 + i, steps, "eval") for i in range(n_eval_ep)]

    if workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")          # each worker needs its own GL context
        with ctx.Pool(workers) as pool:
            results = pool.map(run_episode, jobs)
    else:
        results = [run_episode(j) for j in jobs]

    tr, ev = results[:n_train_ep], results[n_train_ep:]

    # train pairs: on the hop grid, (i, i + delta/hop) index pairs
    k = delta // hop
    zt, ztp, it_, itp = [], [], [], []
    for frames, facs, _ in tr:
        if len(frames) <= k:
            continue
        zt.append(facs[:-k]); ztp.append(facs[k:])
        it_.append(frames[:-k]); itp.append(frames[k:])
    z_t, z_tp1 = np.concatenate(zt), np.concatenate(ztp)
    img_t, img_tp1 = np.concatenate(it_), np.concatenate(itp)

    ev_img = np.concatenate([f for f, _, _ in ev])
    ev_z = np.concatenate([z for _, z, _ in ev])

    mean = (img_t.astype(np.float64) / 255.0).mean(axis=(0, 2, 3)).astype(np.float32)
    std = (img_t.astype(np.float64) / 255.0).std(axis=(0, 2, 3)).astype(np.float32)

    T = os.path.join(out, "train")
    np.save(f"{T}/z_t.npy", z_t); np.save(f"{T}/z_tp1.npy", z_tp1)
    np.save(f"{T}/img_t.npy", img_t); np.save(f"{T}/img_tp1.npy", img_tp1)
    np.save(f"{T}/img_mean.npy", mean); np.save(f"{T}/img_std.npy", std)
    E = os.path.join(out, "eval")
    np.save(f"{E}/z.npy", ev_z); np.save(f"{E}/img.npy", ev_img)

    meta = dict(cell=cell, domain=spec_cell["domain"], task=spec_cell["task"],
                delta=delta, hop=hop, factors=spec_cell["factors"],
                policy=dict(kind="ou", rho=POLICY_RHO, sigma=POLICY_SIG,
                            burn_in=BURN_IN),
                target_pinned=(spec_cell["domain"] == "reacher"),
                plain_floor=bool(spec_cell.get("plain_floor", False)),
                n_train_pairs=int(len(z_t)), n_eval=int(len(ev_z)),
                train_episodes=n_train_ep, eval_episodes=n_eval_ep,
                steps=steps, base_seed=base_seed, img_size=IMG_SIZE)
    print(f"[{cell}] {len(z_t)} train pairs, {len(ev_z)} eval frames -> {out}")
    print(f"      factor std (train z_t): {z_t.std(0).round(3).tolist()}")
    # empirical rho at the spec stride: the on-the-spot spectral sanity check
    zc = (z_t - z_t.mean(0)) / (z_t.std(0) + 1e-8)
    zp = (z_tp1 - z_tp1.mean(0)) / (z_tp1.std(0) + 1e-8)
    rho_emp = (zc * zp).mean(0)
    print(f"      empirical rho(delta={delta}): {rho_emp.round(3).tolist()}")

    # Nonparametric competitor ladder at the SPEC stride. Step 0.9 established
    # that the OU 2-lambda law mispredicts in both directions (conservative on
    # reacher, optimistic on cheetah), so which harmonic modes actually compete
    # must be measured, never extrapolated. Any mode ranking above the fastest
    # factor is an open rung for this cell.
    def _acf(a, b):
        a = (a - a.mean()) / (a.std() + 1e-12)
        b = (b - b.mean()) / (b.std() + 1e-12)
        return float((a * b).mean())

    ladder = {}
    names = spec_cell["factors"]
    for k, nm in enumerate(names):
        ladder[nm] = _acf(z_t[:, k], z_tp1[:, k])
        ladder[f"He2({nm})"] = _acf(z_t[:, k] ** 2, z_tp1[:, k] ** 2)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ladder[f"He11({names[i]},{names[j]})"] = _acf(
                z_t[:, i] * z_t[:, j], z_tp1[:, i] * z_tp1[:, j])
    ranked = sorted(ladder.items(), key=lambda kv: -kv[1])
    rho_fastest = min(ladder[nm] for nm in names)
    open_rungs = [k for k, v in ranked if k not in names and v > rho_fastest]
    print("      measured ladder (spec stride):")
    for k, v in ranked:
        mark = " <-- OPEN RUNG" if k in open_rungs else ""
        print(f"        {k:34s} {v:+.3f}{mark}")
    if open_rungs:
        print(f"      {len(open_rungs)} harmonic mode(s) rank above the fastest "
              f"factor: monitor these during training.")
    meta.update(ladder={k: round(v, 4) for k, v in ranked},
                rho_fastest=round(float(rho_fastest), 4),
                open_rungs=open_rungs)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", required=True, choices=list(CELLS))
    ap.add_argument("--episodes", type=int, default=850)
    ap.add_argument("--eval-episodes", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--base-seed", type=int, default=7000)
    args = ap.parse_args()
    build(args.cell, args.episodes, args.eval_episodes, args.steps,
          args.out, args.workers, args.base_seed)


if __name__ == "__main__":
    main()
