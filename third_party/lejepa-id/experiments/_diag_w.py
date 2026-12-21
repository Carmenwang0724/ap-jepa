from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[3]

import os,sys; os.environ.setdefault("MUJOCO_GL","glfw")
sys.path.insert(0,str(REPO_ROOT / "third_party/lejepa-id/experiments"))
sys.path.insert(0,str(REPO_ROOT / "experiments/synthetic_ou"))
import numpy as np, torch
from losses import gaussianity_loss
from run_synthetic_diag import make_mixing, per_axis_mcc
import torch.nn as nn
def enc():  # match v4: 10->64->64->2
    return nn.Sequential(nn.Linear(10,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,2))
rho=torch.tensor([0.95,0.50]); ns=torch.sqrt(1-rho**2)
for pred in ["diagonal","identity"]:
    torch.manual_seed(0); np.random.seed(0)
    mix=make_mixing(2,10); e=enc(); opt=torch.optim.Adam(e.parameters(),lr=1e-3)
    for step in range(15001):
        z=torch.randn(512,2); eps=torch.randn(512,2); zp=rho*z+ns*eps
        with torch.no_grad(): x=mix(z); xp=mix(zp)
        y=e(x); yp=e(xp)
        if pred=="diagonal":
            w=(y*yp).mean(0)/(y.pow(2).mean(0)+1e-6); py=w*y
        else:
            py=y
        loss=gaussianity_loss(py,yp,y); opt.zero_grad(); loss.backward(); opt.step()
        if step%3000==0:
            with torch.no_grad():
                ze=torch.randn(3000,2); he=e(mix(ze)).numpy()
                mcc,_=per_axis_mcc(he,ze.numpy())
                wv=((y*yp).mean(0)/(y.pow(2).mean(0)+1e-6)).detach().tolist()
            print(f"{pred} step{step}: MCC={mcc:.3f} w={[round(x,3) for x in wv]}",flush=True)
