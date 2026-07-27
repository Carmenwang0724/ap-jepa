#!/usr/bin/env python3
"""Emit a job list for scripts/run_queue.sh, one run per line.

90 pixel runs: per cell, main arm = SIGReg (10 seeds x 2 predictors) and
ablation arm = whitening (5 seeds x 2 predictors). Writing those by hand
invites typos and silently unbalanced arms, so generate them.

    python scripts/gen_jobs.py --cell I            > jobs_cellI.txt
    python scripts/gen_jobs.py --cell II --seeds 2 > jobs_pilot.txt   # pilot first
    python scripts/gen_jobs.py --cell all          > jobs_all.txt

    AP_DRY_RUN=1 ./scripts/run_queue.sh jobs_all.txt

Spec decisions (meeting 2026-07-27):
  - SIGReg is part of the method, so the MAIN arms carry it; whitening-only is
    an ablation (and doubles as the exclusion/danger exhibit). Both predictor
    arms inside a pair always share the regularizer, so the comparison stays
    single-variable in the predictor.
  - NO step cap. Runs go full length. He2 content is MONITORED every eval and
    escape events are REPORTED (rate over seeds), not avoided. An observed
    invasion is data: it degrades single-factor control on the affected
    coordinates only, and the monitor is part of the method.
  - Both predictor arms get the SAME seed set (paired Wilcoxon).

The emitted command lines assume the runner accepts --seed / --lamb / --reg as
CLI overrides so that one line is exactly one model.
"""

from __future__ import annotations

import argparse

PREDICTORS = ("identity", "diagonal")

# (regularizer, n_seeds): sigreg = main results arm, whitening = ablation arm.
ARMS = [("sigreg", 10), ("whitening", 5)]

# Per-regularizer lambda. sigreg: convex weight, mid of Klindt's reported range
# (pilot sweeps it; report per-arm best). whitening: cov-penalty weight; the
# a1_noharm ratio adjudication put the operating point at pred:cov = 4:25,
# i.e. cov weight 6.25 at unit pred weight. The legacy 25 was ~3x too strong
# and manufactured a spurious no-harm gap.
LAMB = {"sigreg": "1e-2", "whitening": "6.25"}

# Per-cell spec. Every number traces back to the Step 0.75 / 0.9 adjudication.
CELLS: dict[str, dict] = {
    "I": {
        "desc": "anisotropic-OU puppet, n=2 raw angles, safe pair rho=(0.70,0.50)",
        "runner": "third_party/lejepa-id/experiments",
        "script": "run_reacher.py --config configs/reacher_diag.yaml",
        "data": "$AP_DATA/reacher/ou/rho=0.70,0.50",
        "boundary": False,
    },
    "II": {
        "desc": "Reacher position frame n=3 {wrist, sh_cos, sh_sin}, delta=56",
        "runner": "experiments/pixel",
        "script": "train_cell.py --cell II",
        "data": "$AP_DATA/reacher/traj/delta=56",
        "boundary": True,   # nonparametric margin CI straddles zero at delta=56
    },
    "III": {
        "desc": "Cheetah position quad {rootz,rooty,bthigh,fthigh} n=4, delta=11",
        "runner": "experiments/pixel",
        "script": "train_cell.py --cell III",
        "data": "$AP_DATA/cheetah/traj/delta=11",
        "boundary": True,   # He2(rootz) - fthigh margin is negative, CI all negative
    },
}


def emit(cell: str, seed_cap: int | None) -> list[str]:
    spec = CELLS[cell]
    lines = [f"# ---- Cell-{cell}: {spec['desc']} ----"]
    if spec["boundary"]:
        lines.append(
            "# BOUNDARY REGIME: full-length runs, He2 monitored every eval; escape"
        )
        lines.append(
            "# events are reported as a rate over seeds, never silenced by a step cap."
        )
    n = 0
    for reg, n_seeds in ARMS:
        if seed_cap is not None:
            n_seeds = min(n_seeds, seed_cap)
        for seed in range(n_seeds):
            # inner loop over predictors keeps the paired arms adjacent in the
            # file, which makes a half finished sweep obvious at a glance
            for pred in PREDICTORS:
                lines.append(
                    f"cd {spec['runner']} && python {spec['script']}"
                    f" --data_dir {spec['data']}"
                    f" --predictor {pred}"
                    f" --reg {reg}"
                    f" --seed {seed}"
                    f" --lamb {LAMB[reg]}"
                    f" --monitor-he2"
                )
                n += 1
    lines.append(f"# ---- {n} runs in Cell-{cell} ----")
    lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", default="all", choices=[*CELLS, "all"])
    ap.add_argument("--seeds", type=int, default=None,
                    help="cap seeds per arm, e.g. --seeds 2 for a pilot pass")
    args = ap.parse_args()

    cells = list(CELLS) if args.cell == "all" else [args.cell]
    out: list[str] = []
    for c in cells:
        out += emit(c, args.seeds)

    total = sum(1 for line in out if line and not line.startswith("#"))
    print("\n".join(out))
    print(f"# TOTAL: {total} runs")


if __name__ == "__main__":
    main()
