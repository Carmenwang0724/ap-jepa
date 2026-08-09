"""Read a finished lambda sweep and apply the pre-registered selection rule.

Written and committed BEFORE the sweep ran, so the operating point is chosen by
a rule fixed in advance rather than by looking at the table. Runs on the node or
on the Mac (results/ has the same layout in both places).

    python scripts/summarize_sweep.py --cell II
    python scripts/summarize_sweep.py --cell II --root /Users/Admin/JEPA/results_gpu/results

THE RULE (registered 2026-08-09, before any sweep result existed):

  retention(lambda) = mean over seeds of  min over factors k of
                      (final per-factor probe R2_k) / (peak over epochs of it)

      The MINIMUM over factors, not the mean: the pilot's failure was one weak
      factor being eroded while the strong one held, and a mean hides exactly
      that. Both quantities come from the per-epoch trace on the same eval
      frames, so the ratio is a clean retention fraction.

  lambda* = the LARGEST lambda whose diagonal arm has retention >= 0.85 and
            mean alignment p < 0.05.

      Largest, because regularization strength is what drives the frame to the
      axes; we want the strongest setting that does not pay for it in erased
      information. If no lambda satisfies both, the script says so and selects
      NOTHING: that outcome is a finding about the SIGReg trade-off and it needs
      a decision with co-author, not an automatic fallback.

Selection uses these seeds only. Certification (Phase 2) re-runs lambda* on
fresh seeds, so the point chosen here is never the point reported.
"""
import argparse
import glob
import json
import os

import numpy as np

RETENTION_MIN = 0.85
P_MAX = 0.05


def load(root, cell):
    runs = []
    for f in sorted(glob.glob(os.path.join(root, "pixel", f"cell{cell}", "*", "result.json"))):
        try:
            runs.append(json.load(open(f)))
        except Exception as e:                                   # noqa: BLE001
            print(f"  ! unreadable, skipped: {f} ({e})")
    return runs


def retention(run):
    """Final / peak of the per-factor probe R2 trace, at the worst factor."""
    tr = run.get("log", {}).get("r2_fast_per")
    if not tr:
        return None
    a = np.asarray(tr, dtype=float)                # (epochs, n_factors)
    peak = a.max(0)
    final = a[-1]
    ok = peak > 1e-6
    if not ok.any():
        return 0.0
    return float(np.min(np.clip(final[ok], 0, None) / peak[ok]))


def agg(runs, key, default=np.nan):
    vals = [r.get(key) for r in runs]
    vals = [v for v in vals if isinstance(v, (int, float))]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (default, default)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="II")
    ap.add_argument("--root", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    args = ap.parse_args()

    runs = load(args.root, args.cell)
    if not runs:
        print(f"no results under {args.root}/pixel/cell{args.cell}")
        return
    print(f"\n{len(runs)} runs, cell {args.cell}\n")

    groups = {}
    for r in runs:
        groups.setdefault((r["reg"], float(r["lamb"]), r["predictor"]), []).append(r)

    hdr = (f"{'reg':<10}{'lambda':>8}  {'pred':<9}{'n':>2}  {'probe':>13}"
           f"{'worst f':>9}{'reten':>7}{'MCC':>7}{'align':>7}{'p':>8}"
           f"{'circleR2':>9}{'k2 deg':>8}")
    print(hdr)
    print("-" * len(hdr))
    table = {}
    for (reg, lamb, pred) in sorted(groups, key=lambda t: (t[0], t[1], t[2])):
        rs = groups[(reg, lamb, pred)]
        probe_m, probe_s = agg(rs, "probe_r2")
        per = np.asarray([r["probe_r2_per"] for r in rs], dtype=float)
        worst = float(per.mean(0).min())
        rets = [x for x in (retention(r) for r in rs) if x is not None]
        ret = float(np.mean(rets)) if rets else float("nan")
        mcc_m, _ = agg(rs, "mcc")
        al = [r.get("alignment_gate", {}).get("alignment") for r in rs]
        al = [v for v in al if isinstance(v, (int, float))]
        p = [r.get("alignment_gate", {}).get("p_sim") for r in rs]
        p = [v for v in p if isinstance(v, (int, float))]
        circ = [list(r.get("gauge", {}).values()) for r in rs]
        circ = [c[0] for c in circ if c]
        k2 = []
        for r in rs:
            for cr in r.get("circle_recovery", {}).values():
                if "k2_deg" in cr:
                    k2.append(cr["k2_deg"])
        row = dict(n=len(rs), probe=probe_m, worst=worst, ret=ret, mcc=mcc_m,
                   align=float(np.mean(al)) if al else float("nan"),
                   p=float(np.mean(p)) if p else float("nan"),
                   circ=float(np.mean(circ)) if circ else float("nan"),
                   k2=float(np.mean(k2)) if k2 else float("nan"))
        table[(reg, lamb, pred)] = row
        print(f"{reg:<10}{lamb:>8g}  {pred:<9}{len(rs):>2}  "
              f"{probe_m:>7.3f}±{probe_s:<5.3f}{worst:>9.3f}{ret:>7.2f}"
              f"{mcc_m:>7.3f}{row['align']:>7.2f}{row['p']:>8.4f}"
              f"{row['circ']:>9.3f}{row['k2']:>8.1f}")

    print(f"\nPre-registered rule: largest lambda with diagonal retention >= "
          f"{RETENTION_MIN} and mean alignment p < {P_MAX}")
    cands = []
    for (reg, lamb, pred), row in table.items():
        if reg != "sigreg" or pred != "diagonal":
            continue
        ok = (row["ret"] >= RETENTION_MIN) and (row["p"] < P_MAX)
        print(f"  lambda={lamb:<8g} retention={row['ret']:.2f} "
              f"p={row['p']:.4f}  -> {'PASS' if ok else 'fail'}")
        if ok:
            cands.append(lamb)
    if cands:
        print(f"\n  lambda* = {max(cands):g}")
        print("  Phase 2: re-run this lambda on FRESH seeds (5-14), all cells.")
    else:
        print("\n  lambda* = NONE. No setting keeps the information and clears "
              "the alignment null together.")
        print("  Do not pick a fallback here. That result is the trade-off "
              "itself and it is a decision to take with co-author:")
        print("    - if whitening retains where SIGReg does not, the main/"
              "ablation split is the thing under discussion;")
        print("    - if neither retains, the erosion is the pixel setting and "
              "not the regulariser, and it belongs in the paper as such.")


if __name__ == "__main__":
    main()
