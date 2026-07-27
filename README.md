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

## Pipeline status

- `third_party/.../run_reacher.py` (Cell-I) and `experiments/pixel/train_cell.py`
  (Cells II/III) both take `--seed / --lamb / --reg / --monitor-he2`, so
  `scripts/gen_jobs.py` output runs one model per process. Both smoke-tested end
  to end on laptop data (both predictors, both regularizers).
- `experiments/pixel/gen_traj_data.py` generates the Cell-II/III trajectory
  datasets under the pinned Step-0 exploration policy (no external h5 needed).
  `MUJOCO_GL` is platform-aware everywhere; headless Linux uses egl.
- Remaining known debt: hardcoded `/Users/Admin/...` paths in the OLDER
  `experiments/paper/` and `experiments/synthetic_ou/` scripts (breaks CPU
  reproduction on other machines; does not touch the GPU path). New scripts are
  path-portable.

Private repository. Keep it private until the paper is through review.
