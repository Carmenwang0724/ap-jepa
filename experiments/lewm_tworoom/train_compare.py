"""Experiment 2 (Two-Room): LeWM vs Sub-JEPA, controlled comparison on real pixels.

Uses the AUTHENTIC upstream modules -- jepa.JEPA (LeWM model), module.ARPredictor/
Embedder/MLP, and subjepa.MultiSubspaceSIGReg (Sub-JEPA's actual regularizer). The
only thing swapped for the LeWM baseline vs Sub-JEPA is the number of subspaces K in
MultiSubspaceSIGReg:
    K = 1   -> global SIGReg on a single full-space (192-dim) rotation  == LeWM
    K = 32  -> Sub-JEPA (subspace Gaussian regularization)

We train both on the Two-Room pixel subset with an identical fixed-LR schedule and step
budget, then evaluate on held-out episodes:
    (1) proprio axis recovery: R^2 / MCC of a linear probe (frozen embedding -> 2D state)
    (2) embedding structure: covariance eigenspectrum + effective rank (participation
        ratio) -- the quantity Sub-JEPA's "relax the global isotropic prior" claim is about.

CPU is used throughout (MPS is ~50x slower here: the SIGReg (K,T,B,num_proj,knots)
tensor falls back to CPU op-by-op).
"""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os, sys, time, json, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(REPO_ROOT / "experiments/lewm_tworoom/Sub-JEPA"))
sys.path.insert(0, str(REPO_ROOT / "experiments/lewm_tworoom/Sub-JEPA/le-wm"))

import numpy as np
import torch
import hdf5plugin  # noqa: F401
import h5py

from jepa import JEPA
from module import ARPredictor, Embedder, MLP
from subjepa import MultiSubspaceSIGReg
from stable_pretraining.backbone.utils import vit_hf

H5 = os.path.expanduser("~/.stable-wm/datasets/tworoom_subset.h5")
OUT_DIR = str(REPO_ROOT / "results/lewm_tworoom")
IMG, PATCH, HID = 224, 14, 192
HISTORY, NPREDS, FRAMESKIP, ACT_DIM = 3, 1, 5, 2
T = HISTORY + NPREDS
NEED = T * FRAMESKIP  # frames of action / window span
DEVICE = "cpu"


def build_model(seed):
    torch.manual_seed(seed)
    encoder = vit_hf("tiny", patch_size=PATCH, image_size=IMG, pretrained=False, use_mask_token=False)
    hidden = encoder.config.hidden_size
    predictor = ARPredictor(num_frames=HISTORY, input_dim=HID, hidden_dim=hidden,
                            output_dim=hidden, depth=6, heads=16, mlp_dim=2048,
                            dim_head=64, dropout=0.1, emb_dropout=0.0)
    action_encoder = Embedder(input_dim=FRAMESKIP * ACT_DIM, emb_dim=HID)
    projector = MLP(hidden, 2048, HID, norm_fn=torch.nn.BatchNorm1d)
    pred_proj = MLP(hidden, 2048, HID, norm_fn=torch.nn.BatchNorm1d)
    model = JEPA(encoder, predictor, action_encoder, projector, pred_proj).to(DEVICE)
    return model


class SubsetSampler:
    """Samples training windows (T frames @ frameskip) and single eval frames from the
    Two-Room subset, split by episode into train / eval."""

    def __init__(self, h5=H5, eval_frac=0.2, seed=0):
        self.f = h5py.File(h5, "r")
        self.ep_off = self.f["ep_offset"][:]
        self.ep_len = self.f["ep_len"][:]
        n = len(self.ep_len)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_eval = int(eval_frac * n)
        self.eval_eps = np.sort(perm[:n_eval])
        self.train_eps = np.sort(perm[n_eval:])
        # valid training windows: (ep, start) with start+NEED <= ep_len
        self.train_windows = []
        for e in self.train_eps:
            L = int(self.ep_len[e]); off = int(self.ep_off[e])
            for s in range(0, L - NEED + 1):
                self.train_windows.append((off + s,))
        self.train_windows = np.array([w[0] for w in self.train_windows], dtype=np.int64)
        print(f"train eps={len(self.train_eps)} windows={len(self.train_windows)} | "
              f"eval eps={len(self.eval_eps)}", flush=True)

    def sample_batch(self, B, rng):
        starts = rng.choice(self.train_windows, size=B, replace=False)
        pil, act = [], []
        for s in starts:
            idx = [s + k * FRAMESKIP for k in range(T)]
            pil.append(self.f["pixels"][idx])                       # (T,H,W,3)
            a = self.f["action"][s:s + NEED].reshape(T, FRAMESKIP * ACT_DIM)
            act.append(a)
        px = np.stack(pil).astype(np.float32) / 255.0
        px = torch.from_numpy(px).permute(0, 1, 4, 2, 3).contiguous()
        action = torch.from_numpy(np.stack(act)).float()
        return px.to(DEVICE), action.to(DEVICE)

    def eval_frames(self, max_frames, rng):
        """Single frames + their proprio, drawn from held-out episodes."""
        idxs = []
        for e in self.eval_eps:
            L = int(self.ep_len[e]); off = int(self.ep_off[e])
            idxs.extend(range(off, off + L))
        idxs = np.array(idxs, dtype=np.int64)
        if len(idxs) > max_frames:
            idxs = np.sort(rng.choice(idxs, size=max_frames, replace=False))
        px = self.f["pixels"][idxs].astype(np.float32) / 255.0      # (M,H,W,3)
        px = torch.from_numpy(px).permute(0, 3, 1, 2).contiguous()
        proprio = self.f["proprio"][idxs].astype(np.float32)
        return px, torch.from_numpy(proprio)


@torch.no_grad()
def encode_frames(model, px, batch=32):
    model.eval()
    embs = []
    for i in range(0, px.shape[0], batch):
        chunk = px[i:i + batch].to(DEVICE)
        out = model.encoder(chunk, interpolate_pos_encoding=True)
        cls = out.last_hidden_state[:, 0]
        emb = model.projector(cls)
        embs.append(emb.cpu())
    return torch.cat(embs, 0).numpy()


def probe_r2(emb, proprio, train_frac=0.5, seed=0):
    """Ridge linear probe emb -> proprio; report per-dim R^2 and MCC (mean |corr|)."""
    from numpy.linalg import lstsq
    rng = np.random.default_rng(seed)
    n = emb.shape[0]
    perm = rng.permutation(n)
    ntr = int(train_frac * n)
    tr, te = perm[:ntr], perm[ntr:]
    X = emb - emb[tr].mean(0)
    Xtr = np.concatenate([X[tr], np.ones((len(tr), 1))], 1)
    Xte = np.concatenate([X[te], np.ones((len(te), 1))], 1)
    Y = proprio
    lam = 1e-2
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
    W = np.linalg.solve(A, Xtr.T @ Y[tr])
    pred = Xte @ W
    r2 = []
    corr = []
    for j in range(Y.shape[1]):
        yt = Y[te, j]; yp = pred[:, j]
        ss_res = ((yt - yp) ** 2).sum()
        ss_tot = ((yt - yt.mean()) ** 2).sum() + 1e-12
        r2.append(1 - ss_res / ss_tot)
        corr.append(abs(np.corrcoef(yt, yp)[0, 1]))
    return {"r2_per_dim": [float(x) for x in r2], "r2_mean": float(np.mean(r2)),
            "mcc": float(np.mean(corr))}


def effective_rank(emb):
    """Participation ratio (PR) of the embedding covariance eigenspectrum, and the
    normalized eigenvalues. PR = (sum lambda)^2 / sum lambda^2; measures how many
    embedding dimensions are effectively used."""
    emb = np.asarray(emb, dtype=np.float64)
    if not np.all(np.isfinite(emb)):
        return {"participation_ratio": float("nan"), "shannon_erank": float("nan"),
                "top10_eigs": [], "total_var": float("nan")}
    X = emb - emb.mean(0)
    C = (X.T @ X) / (X.shape[0] - 1)
    w = np.linalg.eigvalsh(C)
    w = np.clip(w, 0, None)
    pr = (w.sum() ** 2) / ((w ** 2).sum() + 1e-12)
    # Shannon effective rank
    p = w / (w.sum() + 1e-12)
    p = p[p > 0]
    shannon = float(np.exp(-(p * np.log(p)).sum()))
    return {"participation_ratio": float(pr), "shannon_erank": shannon,
            "top10_eigs": [float(x) for x in np.sort(w)[::-1][:10]],
            "total_var": float(w.sum())}


def train_condition(K, steps, bs, lr, num_proj, seed, sampler, warmup=25):
    print(f"\n=== condition K={K} (seed {seed}) ===", flush=True)
    model = build_model(seed)
    sigreg = MultiSubspaceSIGReg(embed_dim=HID, num_subspaces=K, subspace_dim=None,
                                 knots=17, num_proj=num_proj,
                                 init_mode="orthogonal_frozen").to(DEVICE)
    opt = torch.optim.AdamW(list(model.parameters()) + list(sigreg.parameters()),
                            lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(1000 + seed)
    lambd = 0.09
    hist = []
    model.train()
    t0 = time.time()
    for step in range(steps):
        # linear warmup then cosine decay to 10% (mirrors LeWM's schedule shape)
        if step < warmup:
            cur_lr = lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        px, action = sampler.sample_batch(bs, rng)
        batch = {"pixels": px, "action": action}
        out = model.encode(batch)
        emb = out["emb"]; act_emb = out["act_emb"]
        ctx_emb = emb[:, :HISTORY]; ctx_act = act_emb[:, :HISTORY]
        tgt = emb[:, NPREDS:]
        pred = model.predict(ctx_emb, ctx_act)
        pred_loss = (pred - tgt).pow(2).mean()
        sig = sigreg(emb)
        loss = pred_loss + lambd * sig
        if not torch.isfinite(loss):
            print(f"  step {step}: non-finite loss, skipping batch", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 20 == 0 or step == steps - 1:
            dt = (time.time() - t0) / (step + 1)
            print(f"  step {step:4d} loss={loss.item():.4f} pred={pred_loss.item():.4f} "
                  f"sig={sig.item():.4f} ({dt:.1f}s/step)", flush=True)
            hist.append({"step": step, "loss": float(loss.item()),
                         "pred_loss": float(pred_loss.item()), "sigreg": float(sig.item())})
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--num_proj", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_frames", type=int, default=2500)
    ap.add_argument("--Ks", type=int, nargs="+", default=[1, 32])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    sampler = SubsetSampler(seed=args.seed)
    eval_rng = np.random.default_rng(777)
    px_eval, proprio_eval = sampler.eval_frames(args.eval_frames, eval_rng)
    proprio_eval = proprio_eval.numpy()
    print(f"eval frames: {px_eval.shape[0]}", flush=True)

    results = {"config": vars(args), "conditions": {}}
    for K in args.Ks:
        model, hist = train_condition(K, args.steps, args.bs, args.lr, args.num_proj,
                                      args.seed, sampler)
        te = time.time()
        emb = encode_frames(model, px_eval)
        probe = probe_r2(emb, proprio_eval, seed=args.seed)
        erank = effective_rank(emb)
        label = "LeWM(K=1)" if K == 1 else f"Sub-JEPA(K={K})"
        print(f"  [{label}] probe R2={probe['r2_mean']:.4f} MCC={probe['mcc']:.4f} | "
              f"PR={erank['participation_ratio']:.2f} erank={erank['shannon_erank']:.2f} "
              f"(encode+eval {time.time()-te:.0f}s)", flush=True)
        results["conditions"][f"K={K}"] = {
            "label": label, "history": hist, "probe": probe, "erank": erank,
            "final_pred_loss": hist[-1]["pred_loss"], "final_sigreg": hist[-1]["sigreg"],
        }
        with open(os.path.join(OUT_DIR, "compare_results.json"), "w") as fh:
            json.dump(results, fh, indent=2)

    print("\n=== SUMMARY ===", flush=True)
    for k, v in results["conditions"].items():
        print(f"  {v['label']:16s} pred={v['final_pred_loss']:.4f} "
              f"probeR2={v['probe']['r2_mean']:.4f} MCC={v['probe']['mcc']:.4f} "
              f"PR={v['erank']['participation_ratio']:.2f}", flush=True)
    print(f"\nSaved {os.path.join(OUT_DIR, 'compare_results.json')}", flush=True)


if __name__ == "__main__":
    main()
