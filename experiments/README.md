# Experiments

Every script reads and writes paths relative to the repository root. Committed outputs are in [`results/`](../results).

| Folder | What it studies | Hardware |
|---|---|---|
| [`synthetic_ou/`](synthetic_ou) | Whitening against a Gaussianity penalty on controlled OU data: phase transition, escape times | CPU |
| [`paper/`](paper) | Controlled studies of the predictor, the timescale spectrum and the readout | CPU |
| [`pixel/`](pixel) | Pixel encoders on DeepMind Control environments | GPU |
| [`lewm_tworoom/`](lewm_tworoom) | Early LeWM and Sub-JEPA comparison on a Two-Room subset | Apple MPS |

## Names used in the code

| Name | Meaning |
|---|---|
| `diagonal` | Anisotropic predictor, one closed-form coefficient per coordinate |
| `identity` | LeJEPA alignment loss, no predictor |
| `rho1`, `rho2` | Lag-one correlations of the slow and the fast factor |
| `He2 content` | Squared correlation of the fast factor's coordinate with the squared slow factor |
| Cell I | Reacher arm posed by an OU process |
| Cell II | Reacher-hard trajectories |
| Cell III | Cheetah trajectories, exploratory and not in the paper |

## Controlled studies in `paper/`

| Script | Question |
|---|---|
| `exp_ablation53.py` | How does recovery change from an isotropic to a dense predictor? |
| `exp_ndim.py`, `exp_ndim_long.py` | Does recovery hold beyond two factors? |
| `exp_mixing.py` | Does recovery hold across observation maps? |
| `exp_rate.py` | How does the finite-sample error scale with the timescale gap? |
| `exp_realsigreg.py`, `exp_sigreg_boundary.py` | Does the sliced SIGReg test replace the kurtosis penalty? |
| `exp_escape_rate.py` | How likely is the harmonic to replace a factor, given the spectrum? |
| `exp_label_efficiency.py`, `exp_downstream.py` | What does a single-factor readout cost in labels? |
| `exp_sfa.py`, `exp_oracle.py` | How do slow feature analysis and an oracle spectrum compare? |
| `step0_spectrum.py` and later `step0*` files | Which environments have usable timescale spectra? |

## Pixel runs

```bash
# Choose where the rendered data goes
export AP_DATA="$PWD/data"

# Generate Reacher-hard trajectories
python experiments/pixel/gen_traj_data.py --cell II --out "$AP_DATA/cellII"

# Write one training command per line
python scripts/gen_jobs.py --cell II > jobs.txt

# Print the dispatch plan, then launch it
AP_DRY_RUN=1 ./scripts/run_queue.sh jobs.txt
AP_SLOTS="0 1 2 3" ./scripts/run_queue.sh jobs.txt
```

`run_queue.sh` pins one process to one GPU slot and skips finished jobs on a rerun.
