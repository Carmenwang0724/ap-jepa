import sys; sys.path.insert(0,".")
import run_synthetic_diag_v3 as v3
v3.N_STEPS=3000
for pred in ["identity","diagonal"]:
    r=v3.train([0.95,0.50],pred,0)
    print(f"PROBE {pred}: MCC={r['mcc']:.3f} R2={r['r2_hz']:.3f} orth={r['orth_error']:.3f} w={r['w_final']}",flush=True)
