"""
Cell-II / Cell-III pixel trainer + cell-aware evaluation.

One process = one model (queue granularity). Data comes from gen_traj_data.py
(<data_dir>/train, <data_dir>/eval, meta.json). The encoder/losses are the
vendored lejepa-id library, so the objective is Klindt's up to the single
--predictor branch (and the --reg arm choice).

Cells:
  II   reacher n=3  z = [wrist, shoulder_cos, shoulder_sin], delta=56.
       Gauge (pre-registered): wrist is evaluated coordinate-wise; the shoulder
       cos/sin pair is ONE circular coordinate, so it is evaluated as the best
       2-coordinate subspace, which absorbs the angle-offset gauge.
  III  cheetah n=3  z = [bthigh, bshin, ffoot], delta=11 (leg-joint respec;
       the root-DOF quartet died on measured tumble contamination). All gaps
       >= 0.08: coordinate-wise evaluation, no subspace concession.

Evaluation written into result.json per run:
  identifiability:  per-axis MCC (Hungarian |corr|) + the Haar rotation null for
                    that n; per-dim and overall probe R2 (fit train / score eval)
  B1 readability:   best single-coordinate R2 per factor (+ subspace variants
                    per the gauge notes above)
  B3 monitoring:    threshold-alarm balanced accuracy from the best single coord
  A2 parity:        latent interpolation planning (Klindt-style path analysis,
                    L2 geometry, rotation-invariant -> parity expected):
                    nearest-neighbor-decoded true-state path efficiency
  B2 (appendix):    16-label calibrated single-coordinate setpoint retrieval,
                    error on the target factor only. No dynamics and no actions,
                    so it isolates whether the latent COST addresses the right
                    factor; appendix-tier per the 2026-07-27 meeting.
  ladder monitor:   per-epoch max_j |corr(h_j, mode)| over the MEASURED
                    competitor set (He2 of each factor, He11 of each pair);
                    he2_peak/he2_final keep the pure-He2 summary for continuity,
                    ladder_peak/ladder_final carry the full set. No step cap:
                    escape events are data, and the invaded MODE is now
                    identified rather than just detected.

Smoke:
  python train_cell.py --cell II --data_dir <smoke_dir> --predictor diagonal \
      --reg whitening --seed 0 --lamb 6.25 --monitor-he2 --epochs 2
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [
    os.path.join(HERE, "..", "..", "third_party", "lejepa-id", "experiments"),
    os.path.join(HERE, "..", "..", "lejepa-id", "upstream", "experiments"),
]
for _c in _CANDIDATES:
    if os.path.isdir(os.path.join(_c, "lejepa_id")):
        sys.path.insert(0, os.path.abspath(_c))
        break
from lejepa_id.losses import SIGReg, alignment_loss, whitening_loss  # noqa: E402
from lejepa_id.models import make_cnn_encoder                        # noqa: E402

from sklearn.linear_model import LinearRegression                    # noqa: E402
from scipy.optimize import linear_sum_assignment                     # noqa: E402

HAAR_NULL = {2: 0.900, 3: 0.828, 4: 0.774, 5: 0.729}

CELLS = {
    "II": dict(d_latent=3, factors=["wrist", "shoulder_cos", "shoulder_sin"],
               circle_pairs=[(1, 2)],     # shoulder cos/sin = one circular coord
               subspace_pairs=[],
               coordwise=[0]),            # wrist
    # Respec 2026-08-07 (see gen_traj_data.py for the full rationale): leg-joint
    # triple, measured-clean at delta=11 (margin +0.067), all adjacent gaps
    # >= 0.08 so every coordinate is evaluated coordinate-wise, no concessions.
    "III": dict(d_latent=3, factors=["bthigh", "bshin", "ffoot"],
                circle_pairs=[],
                subspace_pairs=[],
                coordwise=[0, 1, 2]),
}

DEFAULTS = dict(epochs=100, batch_size=256, lr=3e-3, n_slices=256,
                n_eval_fast=2000, n_fit=4096, k_shot=16)


# ─────────────────────────────────────────────────────────────────── data ────
class DevicePairs:
    """uint8 pair set resident on `device`, normalized per batch on-device."""
    def __init__(self, img_t, img_tp1, mean, std, bs, device):
        self.a = torch.from_numpy(np.ascontiguousarray(img_t)).to(device)
        self.b = torch.from_numpy(np.ascontiguousarray(img_tp1)).to(device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32,
                                    device=device).view(1, 3, 1, 1)
        self.std = torch.as_tensor(std, dtype=torch.float32,
                                   device=device).view(1, 3, 1, 1) + 1e-6
        self.bs, self.device = bs, device

    def _n(self, u8):
        return (u8.float().div_(255.0) - self.mean) / self.std

    def __len__(self):
        return len(self.a) // self.bs

    def __iter__(self):
        perm = torch.randperm(len(self.a), device=self.device)
        for i in range(0, len(self.a) - self.bs + 1, self.bs):
            idx = perm[i:i + self.bs]
            yield self._n(self.a[idx]), self._n(self.b[idx])


def normalize(img_u8, mean, std):
    x = img_u8.astype(np.float32) / 255.0
    return (x - mean[None, :, None, None]) / (std[None, :, None, None] + 1e-6)


@torch.no_grad()
def embed(encoder, imgs, device, bs=512):
    encoder.eval()
    out = []
    for i in range(0, len(imgs), bs):
        out.append(encoder(imgs[i:i + bs].to(device)).cpu())
    return torch.cat(out).numpy()


# ─────────────────────────────────────────────────────────────── metrics ────
def probe_r2(h_tr, z_tr, h_ev, z_ev):
    per = []
    for k in range(z_tr.shape[1]):
        reg = LinearRegression().fit(h_tr, z_tr[:, k])
        per.append(float(reg.score(h_ev, z_ev[:, k])))
    return per


def single_coord_r2(h_tr, z_tr, h_ev, z_ev):
    best, best_j = [], []
    for k in range(z_tr.shape[1]):
        scores = []
        for j in range(h_tr.shape[1]):
            reg = LinearRegression().fit(h_tr[:, j:j + 1], z_tr[:, k])
            scores.append(reg.score(h_ev[:, j:j + 1], z_ev[:, k]))
        best.append(float(max(scores)))
        best_j.append(int(np.argmax(scores)))
    return best, best_j


def pair_subspace_r2(h_tr, z_tr, h_ev, z_ev, dims):
    """Best 2-embedding-coordinate joint linear predictor of z[:, dims]."""
    n_h = h_tr.shape[1]
    best = -np.inf
    for j1 in range(n_h):
        for j2 in range(j1 + 1, n_h):
            reg = LinearRegression().fit(h_tr[:, [j1, j2]], z_tr[:, dims])
            best = max(best, reg.score(h_ev[:, [j1, j2]], z_ev[:, dims]))
    return float(best)


def competitor_modes(z):
    """Standardized competitor-mode series: He2 of every factor, then He11 of
    every factor pair. These are the modes the measured slowness ladder actually
    ranks near the factors (step0p75); pure He_m for m >= 3 are closed at all
    three cell spectra (rho1^3 < rho_fastest), so monitoring them would be
    monitoring closed rungs. Deriving the open set from the OU power law is not
    reliable in either direction (Step 0.9), which is why gen_traj_data.py
    measures the ladder from the trajectories and this monitor tracks the
    measured competitors rather than a theoretical depth."""
    n = z.shape[1]
    cols, names = [], []
    for k in range(n):
        cols.append(z[:, k] ** 2 - 1.0)
        names.append(f"He2({k})")
    for i in range(n):
        for j in range(i + 1, n):
            cols.append(z[:, i] * z[:, j])
            names.append(f"He11({i},{j})")
    S = np.stack(cols, axis=1)
    S = (S - S.mean(0)) / (S.std(0) + 1e-8)
    return dict(series=S, names=names)


def per_axis_mcc(h, z):
    n_h, n_z = h.shape[1], z.shape[1]
    hs = (h - h.mean(0)) / (h.std(0) + 1e-8)
    zs = (z - z.mean(0)) / (z.std(0) + 1e-8)
    C = np.abs(hs.T @ zs) / len(h)              # (n_h, n_z)
    rows, cols = linear_sum_assignment(-C)
    return float(C[rows, cols].mean()), C[rows, cols].tolist()


def monitor_acc(h_ev, z_ev, best_j):
    accs = []
    for k in range(z_ev.shape[1]):
        target = (z_ev[:, k] > np.median(z_ev[:, k])).astype(int)
        hj = h_ev[:, best_j[k]]
        order = np.argsort(hj)
        t_sorted = target[order]
        cum = np.cumsum(t_sorted)
        total1, ntot = cum[-1], len(target)
        idx = np.arange(1, ntot)
        below1 = cum[:-1]
        above1 = total1 - below1
        acc = ((idx - below1) + above1) / ntot
        accs.append(float(max(acc.max(), 1 - acc.min())))
    return accs


def interp_planning(h_ev, z_ev, rng, n_pairs=100, n_way=8):
    """A2: latent linear interpolation, NN-decoded to true state (analysis-level
    planning, Klindt H.12 style; rotation-invariant so parity is expected).
    Metrics: path efficiency = decoded path length / straight-line true distance
    (>= 1), and max deviation of decoded MIDPOINTS from the true-state chord.
    Endpoint error is NOT a metric: the endpoints' NN is themselves by
    construction, so it is identically zero and carries no information."""
    zs = (z_ev - z_ev.mean(0)) / (z_ev.std(0) + 1e-8)
    ratios, max_dev = [], []
    N = len(h_ev)
    for _ in range(n_pairs):
        i, g = rng.choice(N, 2, replace=False)
        alphas = np.linspace(0, 1, n_way + 2)[1:-1]          # midpoints only
        path_lat = h_ev[i][None] * (1 - alphas[:, None]) + h_ev[g][None] * alphas[:, None]
        d = ((h_ev[None, :, :] - path_lat[:, None, :]) ** 2).sum(-1)
        pz = zs[d.argmin(1)]
        full = np.vstack([zs[i], pz, zs[g]])
        seg = np.linalg.norm(np.diff(full, axis=0), axis=1).sum()
        direct = np.linalg.norm(zs[g] - zs[i]) + 1e-8
        ratios.append(seg / direct)
        chord = zs[i][None] + alphas[:, None] * (zs[g] - zs[i])[None]
        max_dev.append(float(np.linalg.norm(pz - chord, axis=1).max() / direct))
    return float(np.mean(ratios)), float(np.mean(max_dev))


def setpoint_retrieval(h_tr, z_tr, h_ev, z_ev, best_j, k_shot, rng, n_trials=200):
    """Optional B2 proxy (appendix-tier per the 2026-07-27 meeting: closed-loop
    control with actions was deprioritised; B1+B3 carry the payoff): K-label
    calibrated single-coordinate setpoint retrieval. Reports only the achieved
    error on the TARGET factor. A "drift on other factors" metric was removed:
    in a retrieval setting nothing moves from a current state, and a mixed
    (rotated) coordinate can even correlate with off-target factors, so drift
    does not measure the side-effect it suggests."""
    zs_sd = z_ev.std(0) + 1e-8
    servo = []
    n_z = z_ev.shape[1]
    for k in range(n_z):
        j = best_j[k]
        cal_idx = rng.choice(len(h_tr), k_shot, replace=False)
        cal = LinearRegression().fit(z_tr[cal_idx, k:k + 1], h_tr[cal_idx, j])
        errs = []
        for _ in range(n_trials // n_z):
            target_z = np.quantile(z_ev[:, k], rng.uniform(0.1, 0.9))
            target_code = cal.predict([[target_z]])[0]
            pick = np.abs(h_ev[:, j] - target_code).argmin()
            errs.append(abs(z_ev[pick, k] - target_z) / zs_sd[k])
        servo.append(float(np.mean(errs)))
    return servo


# ─────────────────────────────────────────────────────────────── training ────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cell", required=True, choices=list(CELLS))
    p.add_argument("--data_dir", required=True)
    p.add_argument("--predictor", required=True, choices=["identity", "diagonal"])
    p.add_argument("--reg", default="sigreg", choices=["sigreg", "whitening"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lamb", type=float, required=True)
    p.add_argument("--monitor-he2", dest="monitor_he2", action="store_true")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cell = CELLS[args.cell]
    cfg = dict(DEFAULTS)
    if args.epochs:
        cfg["epochs"] = args.epochs

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    T = os.path.join(args.data_dir, "train")
    E = os.path.join(args.data_dir, "eval")
    z_t = np.load(f"{T}/z_t.npy"); z_tp1 = np.load(f"{T}/z_tp1.npy")
    img_t = np.load(f"{T}/img_t.npy"); img_tp1 = np.load(f"{T}/img_tp1.npy")
    mean = np.load(f"{T}/img_mean.npy"); std = np.load(f"{T}/img_std.npy")
    z_ev = np.load(f"{E}/z.npy"); img_ev = np.load(f"{E}/img.npy")
    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    assert meta["cell"] == args.cell, "data_dir was generated for a different cell"

    eval_imgs = torch.from_numpy(normalize(img_ev, mean, std))
    n_fast = min(cfg["n_eval_fast"], len(eval_imgs))

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(10_000 + args.seed)
    encoder = make_cnn_encoder(d_latent=cell["d_latent"], device=device)
    bs = min(cfg["batch_size"], len(img_t))
    loader = DevicePairs(img_t, img_tp1, mean, std, bs, device)
    assert len(loader) > 0, f"no batches: {len(img_t)} pairs < batch {bs}"
    sigreg = SIGReg(n_slices=cfg["n_slices"]).to(device)
    opt = torch.optim.AdamW(encoder.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

    log = {"pred": [], "reg": [], "he2_content": [], "ladder_content": [],
           "r2_fast": []}
    t0 = time.time()
    for epoch in range(cfg["epochs"]):
        encoder.train()
        ep_pred, ep_reg = [], []
        for x_t, x_tp1 in loader:
            y_t, y_tp1 = encoder(x_t), encoder(x_tp1)
            h = torch.stack([y_t, y_tp1], dim=0)
            if args.predictor == "diagonal":
                w = (y_t * y_tp1).mean(0) / (y_t.pow(2).mean(0) + 1e-6)
                L_pred = (w * y_t - y_tp1).pow(2).mean()
            else:
                L_pred = alignment_loss(h)
            if args.reg == "whitening":
                L_reg = whitening_loss(h)
                loss = L_pred + args.lamb * L_reg
            else:
                L_reg = sigreg(h)
                loss = args.lamb * L_reg + (1 - args.lamb) * L_pred
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            ep_pred.append(L_pred.item()); ep_reg.append(L_reg.item())
        sched.step()
        log["pred"].append(float(np.mean(ep_pred)))
        log["reg"].append(float(np.mean(ep_reg)))

        h_fast = embed(encoder, eval_imgs[:n_fast], device)
        zf = z_ev[:n_fast]
        r2f = float(np.mean(probe_r2(h_fast, zf, h_fast, zf)))
        log["r2_fast"].append(r2f)
        if args.monitor_he2:
            hs = (h_fast - h_fast.mean(0)) / (h_fast.std(0) + 1e-8)
            comp = competitor_modes(zf)
            C = np.abs(hs.T @ comp["series"]) / len(hs)
            log["he2_content"].append(C.max(0).tolist()[:zf.shape[1]])  # He2 per factor
            log["ladder_content"].append(dict(zip(comp["names"],
                                                  C.max(0).round(4).tolist())))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            he2s = f"  He2={max(log['he2_content'][-1]):.2f}" if log["he2_content"] else ""
            print(f"  ep {epoch+1:3d}/{cfg['epochs']} pred={log['pred'][-1]:.4f} "
                  f"reg={log['reg'][-1]:.4g} R2fast={r2f:.3f}{he2s}", flush=True)

    # ── final eval ────────────────────────────────────────────────────────
    n_fit = min(cfg["n_fit"], len(img_t))
    fit_imgs = torch.from_numpy(normalize(img_t[:n_fit], mean, std))
    h_tr = embed(encoder, fit_imgs, device)
    z_tr = z_t[:n_fit]
    h_ev = embed(encoder, eval_imgs, device)

    per_probe = probe_r2(h_tr, z_tr, h_ev, z_ev)
    single, best_j = single_coord_r2(h_tr, z_tr, h_ev, z_ev)
    mcc, mcc_per = per_axis_mcc(h_ev, z_ev)
    b3 = monitor_acc(h_ev, z_ev, best_j)
    a2_ratio, a2_dev = interp_planning(h_ev, z_ev, rng)
    b2_servo = setpoint_retrieval(h_tr, z_tr, h_ev, z_ev, best_j,
                                  cfg["k_shot"], rng)
    gauge = {}
    for (c1, c2) in cell["circle_pairs"]:
        gauge[f"circle_{cell['factors'][c1]}_{cell['factors'][c2]}"] = \
            pair_subspace_r2(h_tr, z_tr, h_ev, z_ev, [c1, c2])
    for (c1, c2) in cell["subspace_pairs"]:
        gauge[f"subspace_{cell['factors'][c1]}_{cell['factors'][c2]}"] = \
            pair_subspace_r2(h_tr, z_tr, h_ev, z_ev, [c1, c2])

    run_name = (f"cell{args.cell}_{args.predictor}_{args.reg}"
                f"_lamb={args.lamb:g}_seed={args.seed}")
    out_dir = args.out or os.path.join(HERE, "..", "..", "results", "pixel",
                                       f"cell{args.cell}", run_name)
    os.makedirs(out_dir, exist_ok=True)
    result = dict(
        run_name=run_name, cell=args.cell, predictor=args.predictor,
        reg=args.reg, lamb=args.lamb, seed=args.seed,
        factors=cell["factors"], d_latent=cell["d_latent"],
        haar_null=HAAR_NULL[cell["d_latent"]],
        data_meta=meta,
        probe_r2_per=per_probe, probe_r2=float(np.mean(per_probe)),
        single_coord_r2_per=single, single_coord_r2=float(np.mean(single)),
        single_best_coord=best_j,
        mcc=mcc, mcc_per_axis=mcc_per,
        monitor_acc_per=b3, monitor_acc=float(np.mean(b3)),
        a2_path_ratio=a2_ratio, a2_max_dev=a2_dev,
        b2_servo_err_per=b2_servo,
        gauge=gauge,
        he2_final=(log["he2_content"][-1] if log["he2_content"] else None),
        he2_peak=(float(np.max(log["he2_content"])) if log["he2_content"] else None),
        ladder_final=(log["ladder_content"][-1] if log["ladder_content"] else None),
        ladder_peak=({k: max(d[k] for d in log["ladder_content"])
                      for k in log["ladder_content"][0]}
                     if log["ladder_content"] else None),
        epochs=cfg["epochs"], torch_version=torch.__version__,
        device=str(device),
        gpu_name=(torch.cuda.get_device_name(0) if device.type == "cuda" else None),
        wall_s=round(time.time() - t0, 1),
        log=log,
    )
    torch.save({"encoder_state_dict": encoder.state_dict(),
                "mean": mean, "std": std, "d_latent": cell["d_latent"]},
               os.path.join(out_dir, "checkpoint.pt"))
    json.dump(result, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    print(f"\n  {run_name}")
    print(f"  probe={result['probe_r2']:.3f} single={result['single_coord_r2']:.3f} "
          f"MCC={mcc:.3f} (null {result['haar_null']}) monitor={result['monitor_acc']:.3f}")
    print(f"  A2 path ratio={a2_ratio:.2f} max_dev={a2_dev:.2f}  "
          f"B2 servo={np.mean(b2_servo):.3f}")
    print(f"  gauge={gauge}  he2_peak={result['he2_peak']}")
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
