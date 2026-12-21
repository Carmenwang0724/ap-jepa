"""Isolated smoke test: build the JEPA + Sub-JEPA loss and run a few forward/backward
steps on real Two-Room subset batches. Bypasses Lightning/Manager to pinpoint whether
the model+loss compute correctly and how fast, separate from the training harness.
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(REPO_ROOT / "experiments/lewm_tworoom/Sub-JEPA"))
sys.path.insert(0, str(REPO_ROOT / "experiments/lewm_tworoom/Sub-JEPA/le-wm"))

import numpy as np
import torch
import hdf5plugin  # noqa
import h5py

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 32
print(f"device={DEVICE} num_subspaces={K}", flush=True)

from jepa import JEPA
from module import ARPredictor, Embedder, MLP
from subjepa import MultiSubspaceSIGReg
from stable_pretraining.backbone.utils import vit_hf

H5 = os.path.expanduser("~/.stable-wm/datasets/tworoom_subset.h5")
IMG = 224; PATCH = 14; HID = 192; HISTORY = 3; NPREDS = 1; FRAMESKIP = 5
ACT_DIM = 2

t0 = time.time()
encoder = vit_hf("tiny", patch_size=PATCH, image_size=IMG, pretrained=False, use_mask_token=False)
hidden = encoder.config.hidden_size
predictor = ARPredictor(num_frames=HISTORY, input_dim=HID, hidden_dim=hidden,
                        output_dim=hidden, depth=6, heads=16, mlp_dim=2048,
                        dim_head=64, dropout=0.1, emb_dropout=0.0)
action_encoder = Embedder(input_dim=FRAMESKIP * ACT_DIM, emb_dim=HID)
projector = MLP(hidden, 2048, HID, norm_fn=torch.nn.BatchNorm1d)
pred_proj = MLP(hidden, 2048, HID, norm_fn=torch.nn.BatchNorm1d)
model = JEPA(encoder, predictor, action_encoder, projector, pred_proj).to(DEVICE)
sigreg = MultiSubspaceSIGReg(embed_dim=HID, num_subspaces=K, subspace_dim=None,
                             knots=17, num_proj=1024, init_mode="orthogonal_frozen").to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"model built in {time.time()-t0:.1f}s | params={n_params/1e6:.1f}M | hidden={hidden}", flush=True)

# Build a small batch directly from the h5: T = HISTORY+NPREDS frames, frameskip 5
with h5py.File(H5, "r") as f:
    ep_off = f["ep_offset"][:]; ep_len = f["ep_len"][:]
    T = HISTORY + NPREDS
    need = T * FRAMESKIP           # actions needed (frameskip-stacked per timestep)
    B = 16
    pil, act = [], []
    n = 0
    for e in range(len(ep_len)):
        if ep_len[e] < need:
            continue
        s = int(ep_off[e])
        idx = [s + k * FRAMESKIP for k in range(T)]
        px = f["pixels"][idx]                       # (T,224,224,3) uint8
        # actions: frameskip-stacked -> (T, FRAMESKIP*ACT_DIM)
        a = f["action"][s: s + need]                # (T*FRAMESKIP, 2)
        a = a.reshape(T, FRAMESKIP * ACT_DIM)
        pil.append(px); act.append(a); n += 1
        if n >= B:
            break
    pixels = np.stack(pil).astype(np.float32) / 255.0     # (B,T,H,W,3)
    pixels = torch.from_numpy(pixels).permute(0, 1, 4, 2, 3).contiguous()  # (B,T,3,H,W)
    action = torch.from_numpy(np.stack(act)).float()      # (B,T,FRAMESKIP*ACT_DIM)

pixels = pixels.to(DEVICE); action = action.to(DEVICE)
print(f"batch: pixels {tuple(pixels.shape)} action {tuple(action.shape)}", flush=True)

opt = torch.optim.AdamW(list(model.parameters()) + list(sigreg.parameters()), lr=5e-5)
model.train()
for step in range(3):
    ts = time.time()
    batch = {"pixels": pixels, "action": action}
    out = model.encode(batch)
    emb = out["emb"]                     # (B,T,D)
    act_emb = out["act_emb"]
    ctx_emb = emb[:, :HISTORY]; ctx_act = act_emb[:, :HISTORY]
    tgt = emb[:, NPREDS:]
    pred = model.predict(ctx_emb, ctx_act)
    pred_loss = (pred - tgt).pow(2).mean()
    sig = sigreg(emb)
    loss = pred_loss + 0.09 * sig
    opt.zero_grad(); loss.backward(); opt.step()
    print(f"step {step}: loss={loss.item():.4f} pred={pred_loss.item():.4f} "
          f"sigreg={sig.item():.4f} ({time.time()-ts:.1f}s)", flush=True)

print("SMOKE FORWARD OK", flush=True)
