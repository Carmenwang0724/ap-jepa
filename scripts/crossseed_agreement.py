"""Label-free selection diagnostic: do independently seeded runs land on the
SAME axes? Signed-permutation agreement between two seeds needs no ground truth,
and the theory predicts it tracks identifiability exactly."""
from pathlib import Path

# Locate the repository root
REPO_ROOT = Path(__file__).resolve().parents[1]

import json, glob, itertools, numpy as np
from scipy.optimize import linear_sum_assignment
BASE=str(REPO_ROOT / "results/pixel/cellII")

def mcc(a, b):
    A=(a-a.mean(0))/(a.std(0)+1e-8); B=(b-b.mean(0))/(b.std(0)+1e-8)
    C=np.abs(A.T@B)/len(a); r,c=linear_sum_assignment(-C); return C[r,c].mean()

def haar(n,rng):
    q,r=np.linalg.qr(rng.standard_normal((n,n))); return q*np.sign(np.diag(r))

runs={}
for f in sorted(glob.glob(f'{BASE}/*/result.json')):
    d=json.load(open(f))
    try: E=np.load(f.replace('result.json','embeddings.npz'))
    except FileNotFoundError: continue
    runs[(d['reg'],float(d['lamb']),d['predictor'],d['seed'])]=(E['h_ev'],d)

print(f"{'reg':<10}{'lambda':>7}  {'pred':<9}{'xseed MCC':>11}{'rot null':>10}{'p':>8}   {'label-based align':>18}{'k2 deg':>8}")
print("-"*80)
out={}
for reg,lamb in [('sigreg',1e-3),('sigreg',5e-3),('sigreg',1e-2),('sigreg',5e-2),('whitening',6.25)]:
    for pred in ['diagonal','identity']:
        hs=[(s,runs[(reg,lamb,pred,s)]) for s in range(5) if (reg,lamb,pred,s) in runs]
        if len(hs)<2: continue
        vals=[mcc(a[0],b[0]) for (_,a),(_,b) in itertools.combinations(hs,2)]
        # null: same pair, one of them randomly rotated (destroys shared axes,
        # keeps shared information content) -> what agreement looks like by chance
        rng=np.random.default_rng(0); nulls=[]
        for (_,a),(_,b) in itertools.combinations(hs,2):
            nulls += [mcc(a[0], b[0]@haar(3,rng).T) for _ in range(20)]
        obs, nl = float(np.mean(vals)), np.array(nulls)
        p=(1+(nl>=obs).sum())/(len(nl)+1)
        al=np.mean([d['alignment_gate']['alignment'] for _,(h,d) in hs])
        k2=[]
        for _,(h,d) in hs:
            for cr in d.get('circle_recovery',{}).values():
                if 'k2_deg' in cr: k2.append(cr['k2_deg'])
        out[(reg,lamb,pred)]=(obs,al)
        print(f"{reg:<10}{lamb:>7g}  {pred:<9}{obs:>11.3f}{nl.mean():>10.3f}{p:>8.4f}   {al:>18.2f}{np.mean(k2):>8.1f}")

print("\nDoes the LABEL-FREE number rank the arms the same way as the labelled one?")
for reg,lamb in [('sigreg',1e-3),('sigreg',5e-3),('sigreg',1e-2),('sigreg',5e-2),('whitening',6.25)]:
    if (reg,lamb,'diagonal') not in out: continue
    xd,ad=out[(reg,lamb,'diagonal')]; xi,ai=out[(reg,lamb,'identity')]
    print(f"  {reg} {lamb:<7g} xseed: diag {xd:.3f} vs id {xi:.3f} -> {'diag' if xd>xi else 'id':<4} | "
          f"labelled: diag {ad:.2f} vs id {ai:.2f} -> {'diag' if ad>ai else 'id':<4} | "
          f"{'AGREE' if (xd>xi)==(ad>ai) else 'DISAGREE'}")
