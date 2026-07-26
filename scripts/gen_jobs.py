#!/usr/bin/env python3
"""Emit a job list for scripts/run_queue.sh, one run per line.

The v6 spec is 70 pixel runs:
Cell-I 30, Cell-II 20, Cell-III 20. Writing those by hand invites typos and
silently unbalanced arms, so generate them.

    python scripts/gen_jobs.py --cell I            > jobs_cellI.txt
    python scripts/gen_jobs.py --cell II --seeds 2 > jobs_pilot.txt   # pilot first
    python scripts/gen_jobs.py --cell all          > jobs_all.txt

    AP_DRY_RUN=1 ./scripts/run_queue.sh jobs_all.txt

The emitted command lines assume the runner accepts --seed / --lamb / --reg as
CLI overrides so that one line is exactly one model. run_reacher.py does not do
that yet; see the README, item 1.

Discipline that this script exists to enforce:
  - both predictor arms get the SAME seed set, so the comparison stays paired
    and paired Wilcoxon is valid;
  - Cell-II and Cell-III always carry --monitor-he2 and --max-steps, because
    both are boundary regime.
"""

from __future__ import annotations

import argparse

PREDICTORS = ("identity", "diagonal")

# Per-cell spec. Everything a reviewer would ask "where did that number come
# from" about traces back to the Step 0.75 / 0.9 adjudication.
CELLS: dict[str, dict] = {
    "I": {
        "desc": "anisotropic-OU puppet, n=2 raw angles, safe pair rho=(0.70,0.50)",
        "runner": "third_party/lejepa-id/experiments",
        "script": "run_reacher.py --config configs/reacher_diag.yaml",
        "data": "$AP_DATA/reacher/ou/rho=0.70,0.50",
        # two regularizer arms: SIGReg is Klindt's objective verbatim, whitening is
        # the rotation-neutral control
        "arms": [("sigreg", 10), ("whitening", 5)],
        "lambs": ["1e-2"],
        "boundary": False,
    },
    "II": {
        "desc": "Reacher position frame n=3 {wrist, sh_cos, sh_sin}, delta=56",
        "runner": "experiments/pixel",
        "script": "train_cell.py --cell II",
        "data": "$AP_DATA/reacher/traj/delta=56",
        "arms": [("whitening", 10)],
        "lambs": ["1e-2"],
        "boundary": True,   # nonparametric margin CI straddles zero at delta=56
    },
    "III": {
        "desc": "Cheetah position quad {rootz,rooty,bthigh,fthigh} n=4, delta=11",
        "runner": "experiments/pixel",
        "script": "train_cell.py --cell III",
        "data": "$AP_DATA/cheetah/traj/delta=11",
        "arms": [("whitening", 10)],
        "lambs": ["1e-2"],
        "boundary": True,   # He2(rootz) - fthigh margin is negative, CI all negative
    },
}

# escape time under the OU reading is ~66k steps; cap well inside that margin
MAX_STEPS_BOUNDARY = 30000


def emit(cell: str, seed_cap: int | None) -> list[str]:
    spec = CELLS[cell]
    lines = [
        f"# ---- Cell-{cell}: {spec['desc']} ----",
    ]
    if spec["boundary"]:
        lines.append(
            f"# BOUNDARY REGIME: He2 monitor + step cap {MAX_STEPS_BOUNDARY} are mandatory, "
            "not tunable."
        )
    n = 0
    for reg, n_seeds in spec["arms"]:
        if seed_cap is not None:
            n_seeds = min(n_seeds, seed_cap)
        for seed in range(n_seeds):
            for lamb in spec["lambs"]:
                # inner loop over predictors keeps the paired arms adjacent in the
                # file, which makes a half finished sweep obvious at a glance
                for pred in PREDICTORS:
                    cmd = (
                        f"cd {spec['runner']} && python {spec['script']}"
                        f" --data_dir {spec['data']}"
                        f" --predictor {pred}"
                        f" --reg {reg}"
                        f" --seed {seed}"
                        f" --lamb {lamb}"
                    )
                    if spec["boundary"]:
                        cmd += f" --monitor-he2 --max-steps {MAX_STEPS_BOUNDARY}"
                    lines.append(cmd)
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
