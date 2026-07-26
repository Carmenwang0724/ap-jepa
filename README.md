# ap-jepa

Anisotropic-predictor JEPA: constraining the predictor to be diagonal lowers latent
identifiability from arbitrary rotation `O(n)` to signed permutation.

## Layout

```
theory/            2D OU linear-optimality lemma + numerical check
experiments/
  paper/           spectral qualification of DMC environments (CPU)
  synthetic_ou/    phase-transition and metastability studies
  lewm_tworoom/    Two-Room / Sub-JEPA comparison
repro/             reproduces two upstream curves
third_party/       vendored klindtlab/lejepa-identifiability @ de7503f (MIT)
results/           committed evidence (JSON / CSV / figures)
figs/              paper figures
scripts/           GPU harness
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match nvidia-smi
pip install -r requirements.txt
python scripts/preflight.py
```

## Running on a multi-GPU box

Runs are ~1.1M-parameter CNNs on 64x64 images, so one process per run pinned to one
card, not DDP.

```bash
python scripts/gen_jobs.py --cell all > jobs.txt
AP_SLOTS="0 0 1 1 2 2 3 3 4 4 5 5 6 6 7 7" ./scripts/run_queue.sh jobs.txt
```

`run_queue.sh` pins `CUDA_VISIBLE_DEVICES`, logs per job, and resumes on rerun.

## Known blockers

1. `third_party/lejepa-id/experiments/prerender.py` hardcodes `MUJOCO_GL=glfw`; use
   `egl` on headless Linux.
2. `run_reacher.py` loops seeds and lambdas in-process. It needs `--seed` / `--lamb` /
   `--reg` overrides before the job queue can parallelise.
3. Hardcoded `/Users/Admin/...` paths in `experiments/paper/` and
   `experiments/synthetic_ou/`.

Private repository. Keep it private until the paper is through review.
