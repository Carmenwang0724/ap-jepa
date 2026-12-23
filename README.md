<div align="center">

# AP-JEPA

### Resolving Rotational Ambiguity in JEPA World Models<br>with Anisotropic Predictors

Carmen Wang\* and Xin Gao\*

<sub>\* Equal contribution, author order decided by a coin flip</sub>

[![arXiv](https://img.shields.io/badge/arXiv-2612.24874-b31b1b.svg)](https://arxiv.org/abs/2612.24874)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-1f6feb.svg)](https://arxiv.org/pdf/2612.24874)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org)

[Method](#method) | [Quick start](#quick-start) | [Results](#results) | [Code](#code) | [Citation](#citation)

</div>

<p align="center">
  <img src="assets/method.png" width="92%" alt="AP-JEPA fits one predictor coefficient per coordinate, and a regularizer constrains which features the encoder can use">
</p>

A JEPA can store every physical factor of a scene and still mix them all together. Its dense predictor and its isotropic regularizer do not change when the representation is rotated, so nothing tells the shoulder angle to stay out of the wrist's coordinate.

AP-JEPA replaces the dense predictor with a diagonal one. Each coordinate has to predict its own future, which is easiest when it holds a single factor. The predictor is closed-form, has no learned parameters and uses no labels.

## Method

The loss of the anisotropic predictor splits exactly into two terms (Theorem 1), for whitened representations under reversible dynamics:

$$
\mathcal{L}_{\mathrm{AP}} = \underbrace{\mathcal{L}_{\mathrm{dense}}}_{\text{which subspace}} + \underbrace{\sum_{j \neq l} \mathbb{E}[y_j y_l']^2}_{\text{which basis}}
$$

- **Basis.** The cross-talk term vanishes only when each coordinate follows one factor, provided the factors move at different rates.
- **Subspace.** A nonlinear encoder can still prefer the square of a slow factor to a fast factor. PairSIGReg rules this out by asking consecutive embeddings to be jointly Gaussian.
- **Post-hoc use.** On a frozen representation, minimizing the cross-talk term has a closed form: whiten, then rotate to the eigenbasis of the lagged covariance. This is the rotation computed by AMUSE (Tong et al., 1991). The paper derives it from the JEPA loss and studies when a learned representation meets its assumptions.

## Quick start

```bash
git clone https://github.com/Carmenwang0724/ap-jepa.git
cd ap-jepa
pip install torch numpy scipy
python examples/quickstart.py
```

The script rotates two toy factors by 45 degrees and realigns them. It runs on a CPU in a few seconds.

```text
basis                   dense loss  anisotropic loss     MCC
true factors                0.4251            0.4251   1.000
rotated                     0.4251            0.4773   0.707
post-hoc aligned            0.4246            0.4246   1.000
```

The dense loss cannot tell the first two rows apart. The anisotropic loss can.

**Train with it.** Add two lines to a JEPA training step:

```python
from ap_jepa import PairSIGReg, anisotropic_prediction_loss

regularizer = PairSIGReg(slice_count=256, pair_weight=1.0)

embedding, next_embedding = encoder(observation), encoder(next_observation)
loss = anisotropic_prediction_loss(embedding, next_embedding)
loss = loss + regularizer_weight * regularizer(embedding, next_embedding)
```

**Realign a frozen encoder.** Fit on unlabeled consecutive embeddings:

```python
from ap_jepa import TemporalAlignment

alignment = TemporalAlignment().fit(embedding, next_embedding)
aligned_embedding = alignment.transform(test_embedding)
```

## Results

All numbers come from [arXiv v1](https://arxiv.org/abs/2612.24874v1). MCC asks whether each factor has its own coordinate. Full R² asks whether the factors are linearly readable from all coordinates together.

**Training from scratch** (Tables 2 and 3, mean over five seeds)

| Method | Native transitions<br>MCC | <br>Full R² | Image datasets<br>MCC | <br>Full R² |
|---|:---:|:---:|:---:|:---:|
| BYOL | .636 | .709 | .636 | .757 |
| Barlow Twins | .570 | .692 | .556 | .688 |
| VICReg | .631 | .746 | .517 | .534 |
| SimDINO | .582 | .744 | .504 | .638 |
| LeJEPA | .408 | .602 | .375 | .748 |
| dense + SIGReg | .679 | **.925** | .541 | .809 |
| **AP + SIGReg** | .841 | .910 | .610 | .717 |
| **AP + PairSIGReg** | **.874** | .924 | **.681** | **.880** |

Native transitions average OU-Spiral, Reacher-hard and Cartpole. Image datasets average MPI3D, Falcor3D and Isaac3D, whose transitions are constructed by stepping the factors.

**Frozen I-JEPA and V-JEPA** (Table 4, MPI3D)

| Backbone | Features | MCC | Single-coordinate R² | Full R² |
|---|---|:---:|:---:|:---:|
| I-JEPA ViT-H/14 | native | .283 | .084 | .915 |
| | post-hoc AP | **.909** | **.826** | .913 |
| V-JEPA ViT-L/16 | native | .323 | .107 | .892 |
| | post-hoc AP | **.893** | **.798** | .890 |

The map is fitted on constructed walk pairs in which the two arm axes move at different rates.

**Planning with a world model** (Table 5)

Here the AP terms are added to the loss of [LeWM](https://arxiv.org/abs/2603.19312). Its predictor and planner stay the same.

| Task | LeWM<br>success | + AP terms<br>success | LeWM<br>MCC | + AP terms<br>MCC |
|---|:---:|:---:|:---:|:---:|
| Two-Room | 85% | **100%** | .399 | **.795** |
| Cube | 72.7% | **78.0%** | .352 | **.448** |
| Reacher | 82% | 86% | .443 | **.772** |

Success is measured over 50 episodes per model and averaged over two training seeds, or three for Cube. The Reacher difference in success is within noise.

<p align="center">
  <img src="assets/planning.png" width="80%" alt="Two Cube episodes where LeWM leaves the cube on the table and LeWM with the AP terms reaches the goal">
</p>

The figure shows the first two Cube episodes that only the AP model solves (Figure 3). For this training seed there are 5 such episodes, and 3 that only LeWM solves.

**Low-dimensional readout on Reacher-hard** (Figure 2)

<p align="center">
  <img src="assets/reacher_readout.png" width="80%" alt="Shoulder and wrist angles decoded from frozen representations on five held-out frames">
</p>

<details>
<summary><b>When does it work, and why?</b> (Figure 4)</summary>

<p align="center">
  <img src="assets/mechanism.png" width="95%" alt="Recovery across timescale spectra, axis deviation during training, and readout error against the number of labels">
</p>

(a) Whitening fails once the squared slow factor is more predictable than the fast factor. (b) Only the anisotropic predictors rotate onto the factor axes during training. (c) With two labels, AP + PairSIGReg reads the shoulder angle to within 8.9 degrees.

</details>

### Limits

- Factors that move at the same rate stay mixed with each other. The two arm axes of MPI3D are the clearest case, with MCC near .40.
- The guarantees hold at the population level and assume reversible dynamics. Action-conditioned dynamics are future work.
- The gain is in how information is arranged. A full linear probe reads the factors about equally well from dense + SIGReg on native transitions.

## Code

```text
ap_jepa/           The method: predictors, regularizers, post-hoc alignment, metrics
examples/          Quick start
tests/             Checks of the core package against the paper's equations
experiments/       Research scripts, indexed in experiments/README.md
results/           Outputs of those scripts
scripts/           GPU job queue and sweep summaries
theory/            Numerical check of the two-factor analysis
repro/             Reproduction of two LeJEPA identifiability curves
third_party/       Vendored LeJEPA identifiability code
```

Run the tests with `pip install pytest && pytest tests`. For the pixel experiments, install PyTorch for your CUDA version and then `pip install -r requirements.txt`.

`ap_jepa/` is a compact implementation written from the paper's equations. The research scripts under `experiments/` are the exploratory code behind the controlled studies and the first pixel runs.

**Not released yet:** the PairSIGReg benchmark runs, the external baselines, the image-dataset loaders, the I-JEPA and V-JEPA feature pipeline, and the LeWM integration. The tables above cannot be reproduced end to end from this repository alone.

## Citation

```bibtex
@article{wang2026resolving,
  title   = {Resolving Rotational Ambiguity in JEPA World Models with Anisotropic Predictors},
  author  = {Wang, Carmen and Gao, Xin},
  journal = {arXiv preprint arXiv:2612.24874},
  year    = {2026}
}
```

## License

The code is released under the [MIT license](LICENSE). The figures come from the arXiv paper, which is under CC BY 4.0. The code in `third_party/` keeps its own MIT license.

## Acknowledgements

The pixel experiments build on [lejepa-identifiability](https://github.com/klindtlab/lejepa-identifiability) (Klindt et al., 2026), vendored in `third_party/` under its MIT license. SIGReg comes from [LeJEPA](https://github.com/rbalestr-lab/lejepa) (Balestriero and LeCun, 2025).
