from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]

import os,sys
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
sys.path.insert(0,str(REPO_ROOT / "experiments/lewm_tworoom"))
sys.path.insert(0,str(REPO_ROOT / "experiments/lewm_tworoom/Sub-JEPA"))
sys.path.insert(0,str(REPO_ROOT / "experiments/lewm_tworoom/Sub-JEPA/le-wm"))
import numpy as np, torch, hdf5plugin, h5py
from train_compare import build_model, SubsetSampler, HISTORY, NPREDS
from subjepa import MultiSubspaceSIGReg
torch.manual_seed(0)
s=SubsetSampler(seed=42)
m=build_model(42); sig=MultiSubspaceSIGReg(embed_dim=192,num_subspaces=1,knots=17,num_proj=128,init_mode="orthogonal_frozen")
opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=1e-3)
rng=np.random.default_rng(1)
m.train()
for step in range(6):
    px,act=s.sample_batch(16,rng)
    out=m.encode({"pixels":px,"action":act})
    emb=out["emb"]; ae=out["act_emb"]
    pred=m.predict(emb[:,:HISTORY],ae[:,:HISTORY]); tgt=emb[:,NPREDS:]
    pl=(pred-tgt).pow(2).mean(); sg=sig(emb); loss=pl+0.09*sg
    print(f"step{step} embfinite={torch.isfinite(emb).all().item()} embstd={emb.std().item():.3f} actfinite={torch.isfinite(ae).all().item()} pl={pl.item():.4f} sg={sg.item():.4f}",flush=True)
    opt.zero_grad(); loss.backward()
    gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1e9)
    print(f"   gradnorm={gn.item():.3e}",flush=True)
    opt.step()
