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
  GATE:             alignment_gate = MCC against the Haar null CONDITIONED on
                    this run's own recovery vector (AUDIT 2026-08-09 addendum).
                    Raw MCC vs the perfect-recovery 0.828 is unpassable below
                    probe R2 ~0.686 whatever the alignment, so 0.828 stays a
                    reported anchor and this is the decision rule. Reduces to
                    0.828 exactly at perfect recovery.
  circle gauge:     for a circular factor, angular error after K labels fix the
                    origin and handedness (k=1 reported pessimistically), plus
                    the gauge-free subspace R2 in `gauge`
  per-epoch trace:  r2_fast_per / single_fast_per / mcc_fast / align_frac, so
                    information loss and alignment loss are separable in time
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
    # Cell-I is the OU puppet (prepare_cellI.py builds its data_dir): z is drawn
    # as standard normal joint angles and the frame is a deterministic render of
    # z alone, so the theory's premises hold by construction and there is no
    # unmodeled slow content for the slots to be auctioned to. n=2, no gauge
    # freedom, coordinate-wise throughout.
    "I": dict(d_latent=2, factors=["shoulder", "wrist"],
              circle_pairs=[], subspace_pairs=[],
              coordwise=[0, 1]),
    # IF = Cell-I at the FRONTIER spectrum (0.50, 0.30), registered with the
    # design law (AUDIT, commit 3db4289) before any Cell-I run: same spectral
    # gap 0.20 as (0.70, 0.50) but margin 0.050 instead of 0.010. The thin-
    # margin half of the law's prediction landed (whitening at +0.010 invaded
    # 40/40); this cell is the other half.
    "IF": dict(d_latent=2, factors=["shoulder", "wrist"],
               circle_pairs=[], subspace_pairs=[],
               coordwise=[0, 1]),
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
    # IIIP = Cell-III on plain-floor data (gen_traj_data CELLS["IIIP"]): the
    # scrolling ground texture was the largest slot occupier in the d=8 audit
    # (42/120 slots); with it removed the visible state is exactly 8 DOFs.
    "IIIP": dict(d_latent=3, factors=["bthigh", "bshin", "ffoot"],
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
    return best_pair_subspace(h_tr, z_tr, h_ev, z_ev, dims)[0]


def best_pair_subspace(h_tr, z_tr, h_ev, z_ev, dims):
    """As pair_subspace_r2, but also reports WHICH embedding pair won. The
    circular-gauge evaluation needs the pair, because it reads an angle off it."""
    n_h = h_tr.shape[1]
    best, pair = -np.inf, (0, min(1, n_h - 1))
    for j1 in range(n_h):
        for j2 in range(j1 + 1, n_h):
            reg = LinearRegression().fit(h_tr[:, [j1, j2]], z_tr[:, dims])
            sc = reg.score(h_ev[:, [j1, j2]], z_ev[:, dims])
            if sc > best:
                best, pair = sc, (j1, j2)
    return float(best), pair


def wrap_angle(a):
    """Wrap to (-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def circle_recovery(h_tr, z_tr, h_ev, z_ev, dims, rng,
                    k_shots=(1, 2, 4, 8, 16), n_trials=200):
    """Gauge-aware recovery of a circular factor (pre-registered for Cell-II's
    shoulder cos/sin pair, section5_1_plan P2).

    A circle survives in the representation only up to its angle origin and its
    handedness, and no unsupervised objective can fix either. Recovery therefore
    splits in two. The gauge-free half is how well an embedding pair spans the
    circle at all (pair_subspace_r2, reported separately as `gauge`). The half
    scored here is how many labels it takes to pin the gauge down, which the
    label-efficiency argument predicts is O(1) rather than O(n^2).

    The latent angle is read with NO labels: the winning pair is whitened on
    train statistics, so an elongated circle is not scored as a broken one, and
    phi = atan2 of the whitened pair. The k labels then fit an offset and a sign
    and nothing else. One label cannot identify the sign, so k=1 reports the
    WORSE of the two signs: the number never flatters what a single label buys.
    """
    _, (j1, j2) = best_pair_subspace(h_tr, z_tr, h_ev, z_ev, dims)
    A_tr, A_ev = h_tr[:, [j1, j2]], h_ev[:, [j1, j2]]
    mu = A_tr.mean(0)
    cov = np.cov((A_tr - mu).T) + 1e-8 * np.eye(2)
    evals, evecs = np.linalg.eigh(cov)
    W = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-12))) @ evecs.T
    U_tr, U_ev = (A_tr - mu) @ W, (A_ev - mu) @ W
    phi_tr = np.arctan2(U_tr[:, 1], U_tr[:, 0])
    phi_ev = np.arctan2(U_ev[:, 1], U_ev[:, 0])
    th_tr = np.arctan2(z_tr[:, dims[1]], z_tr[:, dims[0]])
    th_ev = np.arctan2(z_ev[:, dims[1]], z_ev[:, dims[0]])

    def fit_gauge(sign, idx):
        d = wrap_angle(th_tr[idx] - sign * phi_tr[idx])
        off = np.arctan2(np.sin(d).mean(), np.cos(d).mean())
        cal = float(np.abs(wrap_angle(th_tr[idx] - (sign * phi_tr[idx] + off))).mean())
        ev = float(np.median(np.abs(wrap_angle(th_ev - (sign * phi_ev + off)))))
        return cal, ev

    # Handedness is a property of the representation, not of a calibration
    # draw, so it is settled once against all train labels. Picking it per draw
    # by EVAL error would be oracle selection and would make one label look
    # better than two.
    all_idx = np.arange(len(h_tr))
    global_sign = min((1.0, -1.0), key=lambda sg: fit_gauge(sg, all_idx)[0])

    out = {}
    for k in k_shots:
        if k > len(h_tr):
            continue
        errs, given_sign = [], []
        for _ in range(n_trials):
            idx = rng.choice(len(h_tr), k, replace=False)
            cands = [fit_gauge(sg, idx) for sg in (1.0, -1.0)]
            if k == 1:
                given_sign.append(fit_gauge(global_sign, idx)[1])
                errs.append(max(ev for _, ev in cands))       # sign unidentified
            else:
                errs.append(min(cands, key=lambda t: t[0])[1])
        out[f"k{k}_deg"] = float(np.degrees(np.median(errs)))
        if k == 1:
            # Splits the gauge into its two parts: one label buys the ORIGIN
            # (this number), and the handedness bit is what the k=1 pessimistic
            # number above is paying for. Two labels buy both.
            out["k1_given_sign_deg"] = float(np.degrees(np.median(given_sign)))
    grid = np.linspace(-np.pi, np.pi, 361)
    out["chance_deg"] = float(np.degrees(
        min(np.median(np.abs(wrap_angle(th_ev - c))) for c in grid)))
    out["pair"] = [int(j1), int(j2)]
    return out


def haar_orthogonal(n, rng, n_rows=None):
    """Haar-uniform sample from O(n): QR of a Gaussian matrix, signs corrected.
    With n_rows > n, a uniform Stiefel frame (n_rows x n, orthonormal columns):
    the null for a d_latent > n run, where n factors hide among d coordinates."""
    q, r = np.linalg.qr(rng.standard_normal((n_rows or n, n)))
    return q * np.sign(np.diag(r))


def conditioned_alignment(probe_r2_per, mcc_obs, n_sim=4000, seed=0,
                          n_latent=None):
    """The registered identifiability gate (AUDIT 2026-08-09, addendum item 4).

    Raw MCC is bounded above by mean_k sqrt(probe R2_k), so a representation
    that recovers only part of the latent cannot reach the perfect-recovery Haar
    null however well aligned it is: testing against 0.828 measures recovery,
    not alignment. The null is therefore simulated at the run's OWN recovery
    level. For h = Q zhat with zhat_k = s_k z_k + sqrt(1 - s_k^2) e_k we have
    corr(h_i, z_k) = Q_ik s_k exactly, and s_k = sqrt(probe R2_k) is
    rotation-invariant, so the null is fixed by quantities the run already
    records rather than by anything chosen after seeing the result. At s = 1 it
    returns HAAR_NULL[n], so it generalizes that anchor instead of replacing it.

    probe_r2_per MUST be measured on the same sample as mcc_obs. Matched |corr|
    for factor k is bounded by that factor's multiple correlation with all of h
    ON THE SAME DATA, so ceiling bounds MCC only when the two share a sample.
    Feeding the train-fit/eval-scored probe here (which the run also reports, as
    the honest generalization number) let a smoke run return alignment 2.31.
    """
    s = np.sqrt(np.clip(np.asarray(probe_r2_per, dtype=float), 0.0, 1.0))
    rng = np.random.default_rng(seed)
    sims = np.empty(n_sim)
    for i in range(n_sim):
        C = np.abs(haar_orthogonal(len(s), rng, n_rows=n_latent) * s[None, :])
        rows, cols = linear_sum_assignment(-C)
        sims[i] = C[rows, cols].mean()
    null_mean, ceiling = float(sims.mean()), float(s.mean())
    span = ceiling - null_mean
    return dict(
        null_mean=null_mean, null_sd=float(sims.std()), ceiling=ceiling,
        alignment=(float((mcc_obs - null_mean) / span) if span > 1e-9 else None),
        p_sim=float((1 + int((sims >= mcc_obs).sum())) / (n_sim + 1)),
        n_sim=n_sim)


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
    p.add_argument("--d_latent", type=int, default=None,
                   help="override the cell's latent width (slot-economy runs: "
                        "give unmodeled scene state somewhere to live)")
    p.add_argument("--wanchor", type=float, default=0.0,
                   help="additive whitening anchor on top of the SIGReg convex "
                        "combination. The two regularisers patch each other's "
                        "measured failure modes: whitening pins the variance "
                        "(closing the BN ratchet and the opt-out escape route) "
                        "but admits harmonics; SIGReg repels harmonics but "
                        "leaves variance soft at low lambda. Same shape as the "
                        "synthetic library's combined gaussianity_loss "
                        "(pred + cov + kurt).")
    args = p.parse_args()
    if args.wanchor > 0 and args.reg != "sigreg":
        raise SystemExit("--wanchor composes with --reg sigreg only")

    cell = dict(CELLS[args.cell])
    if args.d_latent:
        cell["d_latent"] = args.d_latent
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
           "r2_fast": [], "r2_fast_per": [], "single_fast_per": [],
           "mcc_fast": [], "ceiling_fast": [], "align_frac": [], "w_per": []}
    t0 = time.time()
    for epoch in range(cfg["epochs"]):
        encoder.train()
        ep_pred, ep_reg, ep_w = [], [], []
        for x_t, x_tp1 in loader:
            y_t, y_tp1 = encoder(x_t), encoder(x_tp1)
            h = torch.stack([y_t, y_tp1], dim=0)
            if args.predictor == "diagonal":
                w = (y_t * y_tp1).mean(0) / (y_t.pow(2).mean(0) + 1e-6)
                # The fitted gain is the collapse-channel thermometer (Phase 1:
                # the diagonal arm dies at lambda <= 1e-3 with pred pinned at 0
                # while identity survives; w -> 0 is that feedback loop turning).
                ep_w.append(w.detach().cpu().numpy())
                L_pred = (w * y_t - y_tp1).pow(2).mean()
            else:
                L_pred = alignment_loss(h)
            if args.reg == "whitening":
                L_reg = whitening_loss(h)
                loss = L_pred + args.lamb * L_reg
            else:
                L_reg = sigreg(h)
                loss = args.lamb * L_reg + (1 - args.lamb) * L_pred
                if args.wanchor > 0:
                    loss = loss + args.wanchor * whitening_loss(h)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            ep_pred.append(L_pred.item()); ep_reg.append(L_reg.item())
        sched.step()
        log["pred"].append(float(np.mean(ep_pred)))
        log["reg"].append(float(np.mean(ep_reg)))
        if ep_w:
            log["w_per"].append(np.mean(ep_w, 0).tolist())

        h_fast = embed(encoder, eval_imgs[:n_fast], device)
        zf = z_ev[:n_fast]
        # Per factor, not just the mean. The pilot logged one r2_fast number,
        # which cannot say WHICH factor is being eroded, and that is exactly the
        # question the lambda sweep asks. mcc_fast / ceiling_fast add the
        # alignment half of the same trace: align_frac is MCC as a fraction of
        # the ceiling that this epoch's recovery allows, so an epoch that loses
        # information does not read as an epoch that lost alignment. The full
        # conditioned null stays a final-eval cost; align_frac is monotone in it.
        per_f = probe_r2(h_fast, zf, h_fast, zf)
        sing_f, _ = single_coord_r2(h_fast, zf, h_fast, zf)
        mcc_f, _ = per_axis_mcc(h_fast, zf)
        ceil_f = float(np.mean(np.sqrt(np.clip(per_f, 0.0, 1.0))))
        r2f = float(np.mean(per_f))
        log["r2_fast"].append(r2f)
        log["r2_fast_per"].append(per_f)
        log["single_fast_per"].append(sing_f)
        log["mcc_fast"].append(mcc_f)
        log["ceiling_fast"].append(ceil_f)
        log["align_frac"].append(float(mcc_f / ceil_f) if ceil_f > 1e-9 else None)
        if args.monitor_he2:
            hs = (h_fast - h_fast.mean(0)) / (h_fast.std(0) + 1e-8)
            comp = competitor_modes(zf)
            C = np.abs(hs.T @ comp["series"]) / len(hs)
            log["he2_content"].append(C.max(0).tolist()[:zf.shape[1]])  # He2 per factor
            log["ladder_content"].append(dict(zip(comp["names"],
                                                  C.max(0).round(4).tolist())))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            he2s = f"  He2={max(log['he2_content'][-1]):.2f}" if log["he2_content"] else ""
            af = log["align_frac"][-1]
            print(f"  ep {epoch+1:3d}/{cfg['epochs']} pred={log['pred'][-1]:.4f} "
                  f"reg={log['reg'][-1]:.4g} R2fast={r2f:.3f} "
                  f"per=[{' '.join(f'{v:.2f}' for v in per_f)}] "
                  f"align={af if af is not None else float('nan'):.2f}{he2s}",
                  flush=True)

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
    # Same-sample probe, for the gate only: see conditioned_alignment.
    per_probe_ev = probe_r2(h_ev, z_ev, h_ev, z_ev)
    gate = conditioned_alignment(per_probe_ev, mcc, seed=args.seed,
                                 n_latent=cell["d_latent"])
    circle = {}
    for (c1, c2) in cell["circle_pairs"]:
        circle[f"circle_{cell['factors'][c1]}_{cell['factors'][c2]}"] = \
            circle_recovery(h_tr, z_tr, h_ev, z_ev, [c1, c2], rng)

    run_name = (f"cell{args.cell}_{args.predictor}"
                f"{'_wa=%g' % args.wanchor if args.wanchor > 0 else ''}_{args.reg}"
                f"_lamb={args.lamb:g}_seed={args.seed}"
                + (f"_d={cell['d_latent']}" if args.d_latent else ""))
    out_dir = args.out or os.path.join(HERE, "..", "..", "results", "pixel",
                                       f"cell{args.cell}", run_name)
    os.makedirs(out_dir, exist_ok=True)
    result = dict(
        run_name=run_name, cell=args.cell, predictor=args.predictor,
        wanchor=args.wanchor,
        reg=args.reg, lamb=args.lamb, seed=args.seed,
        factors=cell["factors"], d_latent=cell["d_latent"],
        haar_null=HAAR_NULL.get(cell["d_latent"]),
        data_meta=meta,
        probe_r2_per=per_probe, probe_r2=float(np.mean(per_probe)),
        probe_r2_per_insample=per_probe_ev,
        single_coord_r2_per=single, single_coord_r2=float(np.mean(single)),
        single_best_coord=best_j,
        mcc=mcc, mcc_per_axis=mcc_per,
        monitor_acc_per=b3, monitor_acc=float(np.mean(b3)),
        a2_path_ratio=a2_ratio, a2_max_dev=a2_dev,
        b2_servo_err_per=b2_servo,
        gauge=gauge,
        alignment_gate=gate,
        circle_recovery=circle,
        he2_final=(log["he2_content"][-1] if log["he2_content"] else None),
        he2_peak=(float(np.max(log["he2_content"])) if log["he2_content"] else None),
        ladder_final=(log["ladder_content"][-1] if log["ladder_content"] else None),
        ladder_peak=({k: max(d[k] for d in log["ladder_content"])
                      for k in log["ladder_content"][0]}
                     if log["ladder_content"] else None),
        w_final=(log["w_per"][-1] if log["w_per"] else None),
        epochs=cfg["epochs"], torch_version=torch.__version__,
        device=str(device),
        gpu_name=(torch.cuda.get_device_name(0) if device.type == "cuda" else None),
        wall_s=round(time.time() - t0, 1),
        log=log,
    )
    torch.save({"encoder_state_dict": encoder.state_dict(),
                "mean": mean, "std": std, "d_latent": cell["d_latent"]},
               os.path.join(out_dir, "checkpoint.pt"))
    # Embeddings, not just summaries: with h and z saved, every eval-side
    # question (a non-parametric rotation null that assumes nothing about the
    # error structure, a rotated factor basis, block metrics we have not thought
    # of yet) is answerable without occupying the box again. ~150 KB per run,
    # and box_pull excludes *.npy but not *.npz, so it comes home with results.
    np.savez_compressed(
        os.path.join(out_dir, "embeddings.npz"),
        h_ev=h_ev.astype(np.float32), z_ev=z_ev.astype(np.float32),
        h_tr=h_tr.astype(np.float32), z_tr=z_tr.astype(np.float32))
    json.dump(result, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    print(f"\n  {run_name}")
    print(f"  probe={result['probe_r2']:.3f} single={result['single_coord_r2']:.3f} "
          f"MCC={mcc:.3f} (null {result['haar_null']}) monitor={result['monitor_acc']:.3f}")
    print(f"  GATE alignment={gate['alignment']:.2f} "
          f"(MCC {mcc:.3f} vs null {gate['null_mean']:.3f}, "
          f"ceiling {gate['ceiling']:.3f}, p={gate['p_sim']:.4f})")
    print(f"  A2 path ratio={a2_ratio:.2f} max_dev={a2_dev:.2f}  "
          f"B2 servo={np.mean(b2_servo):.3f}")
    print(f"  gauge={gauge}  he2_peak={result['he2_peak']}")
    for name, cr in circle.items():
        ks = " ".join(f"{k}={cr[k]:.1f}" for k in cr if k.endswith("_deg"))
        print(f"  {name}: {ks}")
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
