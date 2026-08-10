"""Test WHAT a trained Cell-III encoder actually encodes. Run ON THE NODE.

The Phase-1 Cell-III sweep produced leg-factor probe R2 <= 0.15 at every lambda
with pred loss healthy (0.09-0.23), reg satisfied, and w near 1: not a collapse.
Hypothesis: the cheetah scene contains UNMODELED slow state (rootz height, rooty
pitch, the three un-named joints) that outcompetes the named leg factors for the
three latent slots, because at delta=11 root pose is far more predictable than
any leg joint. The certified ladder only ever contained harmonics of the NAMED
factors, so this competitor class was outside the certification.

This script settles it directly: roll fresh episodes from the same pinned OU
policy, render the same camera, embed with a trained checkpoint, and probe every
generalized coordinate (and speed) against the embedding. If the hypothesis is
right, rootz/rooty probe HIGH while bthigh/bshin/ffoot sit at the sweep's ~0.1.
Fresh episodes are fine here: the question is what h encodes, not its score on
the certified eval set.

    python verify_cellIII_nuisance.py \
        --checkpoint ../../results/pixel/cellIII/cellIII_diagonal_sigreg_lamb=0.5_seed=0/checkpoint.pt
"""
import argparse
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "glfw")
else:
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from dm_control import suite
from sklearn.linear_model import LinearRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_traj_data import IMG_SIZE, BURN_IN, POLICY_RHO, POLICY_SIG   # noqa: E402
for _c in [os.path.join(HERE, "..", "..", "third_party", "lejepa-id", "experiments"),
           os.path.join(HERE, "..", "..", "lejepa-id", "upstream", "experiments")]:
    if os.path.isdir(os.path.join(_c, "lejepa_id")):
        sys.path.insert(0, os.path.abspath(_c))
        break

QPOS_NAMES = ["rootx", "rootz", "rooty",
              "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
NAMED = {"bthigh", "bshin", "ffoot"}


def rollout(env, rng, steps):
    spec = env.action_spec()
    env.reset()
    a = np.zeros(spec.shape)
    frames, states = [], []
    for t in range(BURN_IN + steps):
        a = POLICY_RHO * a + POLICY_SIG * np.sqrt(1 - POLICY_RHO ** 2) \
            * rng.standard_normal(spec.shape)
        a = np.clip(a, spec.minimum, spec.maximum)
        env.step(a)
        if t >= BURN_IN:
            states.append(np.concatenate([env.physics.data.qpos.copy(),
                                          [np.linalg.norm(env.physics.data.qvel[:1])]]))
            frames.append(env.physics.render(IMG_SIZE, IMG_SIZE, camera_id=0)
                          .transpose(2, 0, 1))
    return np.asarray(frames, np.uint8), np.asarray(states, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--steps", type=int, default=250)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from lejepa_id.models import make_cnn_encoder
    enc = make_cnn_encoder(d_latent=ck["d_latent"], device=device)
    enc.load_state_dict(ck["encoder_state_dict"])
    enc.eval()
    mean = np.asarray(ck["mean"], np.float32)
    std = np.asarray(ck["std"], np.float32) + 1e-6

    env = suite.load("cheetah", "run")
    F, S = [], []
    for ep in range(args.episodes):
        f, s = rollout(env, np.random.default_rng(555_000 + ep), args.steps)
        F.append(f); S.append(s)
    F, S = np.concatenate(F), np.concatenate(S)
    names = QPOS_NAMES + ["|rootx_vel|"]

    x = F.astype(np.float32) / 255.0
    x = (x - mean[None, :, None, None]) / (std[None, :, None, None])
    with torch.no_grad():
        h = torch.cat([enc(torch.from_numpy(x[i:i + 256]).to(device)).cpu()
                       for i in range(0, len(x), 256)]).numpy()

    half = len(h) // 2
    print(f"\n{os.path.basename(os.path.dirname(args.checkpoint))}")
    print(f"{len(h)} frames, d_latent={ck['d_latent']}. Probe R2 of every state dim "
          f"from h (fit first half, score second half):\n")
    rows = []
    for k, name in enumerate(names):
        reg = LinearRegression().fit(h[:half], S[:half, k])
        rows.append((name, reg.score(h[half:], S[half:, k])))
    for name, r2 in sorted(rows, key=lambda t: -t[1]):
        tag = "  <- NAMED FACTOR" if name in NAMED else ""
        print(f"   {name:<12} {r2:6.3f}{tag}")
    named_mean = np.mean([r for n, r in rows if n in NAMED])
    other = [r for n, r in rows if n not in NAMED and n != "rootx"]
    print(f"\n   named-factor mean {named_mean:.3f}   best unmodeled {max(other):.3f}")
    print("   verdict:", "SLOTS TAKEN BY UNMODELED STATE" if max(other) > 2 * max(named_mean, 0.05)
          else "hypothesis NOT supported, look elsewhere")


if __name__ == "__main__":
    main()
