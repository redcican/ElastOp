# ElastOp

**A foundation model that predicts coarse operators for waves and equilibrium in heterogeneous elastic solids.**

ElastOp does not predict wave fields. A convolutional network reads the fine-scale stiffness map of a
heterogeneous solid and returns the coefficients of a coarse elastodynamic operator: a symmetric positive
definite stiffness on a grid finer than the displacement grid of a coarse pseudo-spectral solver. The unchanged
classical solver with this operator is the prediction. The network sees neither a load nor a wave field, so one
set of weights serves any load, initial state, time horizon and domain size, and static equilibrium as well.

![Overview](assets/overview.png)

Code for the paper *A foundation model that predicts coarse operators for waves and equilibrium in heterogeneous
elastic solids* (Shikun Chen, manuscript in preparation). Trained weights:
[huggingface.co/Shikun/ElastOp](https://huggingface.co/Shikun/ElastOp). Reference data:
[huggingface.co/datasets/Shikun/ElastOp-data](https://huggingface.co/datasets/Shikun/ElastOp-data).

## Results in brief

All numbers are relative errors of velocity and strain on the coarse grid with respect to the filtered fine
solution, averaged over the trajectory, on media that were not used for training (184 test trajectories,
stiffness contrast up to 50, fine grid 512², 64² unknowns).

| Model on the 64² grid | Error |
|---|---|
| **ElastOp** (three seeds: 0.96, 0.95, 0.95 %) | **0.96 %** |
| Best classical coefficient rule (non-periodic homogenization) | 4.80 % |
| Filtered log-stiffness / stiffness sampled at the nodes | 5.39 % / 7.66 % |
| Best learned field model (U-Net, autoregressive, 19 h of training) | 3.43 % |
| FNO, autoregressive / Poseidon, fine-tuned / FNO, direct | 14.3 % / 30.2 % / 35.5 % |
| Static-condensation operator (reference without learning, 8 trajectories) | 0.04 % |

Without retraining, the same weights give 0.5 % for localized impacts, 0.4 to 1.1 % for inclusion shapes absent
from training (disks, laminates, Voronoi grains), 2.2 % on a horizon four times longer, 1.6 % on a domain of 4×4
cells, and static displacement and strain fields four to seven times more accurate than the best classical
rule. The energy of a prediction is conserved to 3×10⁻⁵ over the long horizon. A three-dimensional model with
32³ unknowns has 1.1 %, against 4.3 % for the best rule.

Limits that the paper states and that apply to this code:

- At equal operation count, the learned operator is 1.2 to 2.2 times more accurate than the classical solver on
  a finer grid; below an error of about 1 %, the classical solver on a finer grid is cheaper. No speed-up is
  claimed in that range.
- The effective (homogenized) stiffness of a cell is predicted less accurately than by non-periodic
  homogenization.
- Periodic domains, linear elasticity, unit density, interfaces resolved by the fine grid; loads that are slow
  with respect to the sub-grid modes (no impulsive starts). One set of weights per solution grid, coefficient
  grid and dimension.

## Installation

```bash
git clone https://github.com/redcican/ElastOp.git
cd ElastOp
pip install -r requirements.txt        # torch, numpy, safetensors, huggingface_hub
python -m pytest -q tests              # optional: structural tests of the operator, a few seconds on a CPU
```

The code is a set of scripts that are run from the repository root; nothing has to be installed as a package.
Developed with Python 3.11 and PyTorch 2.1 on two GPUs with 16 GB each; the two-dimensional model trains in
4.1 hours on one of them.

## Quick start

```bash
python examples/quickstart.py --device cuda:0
```

generates a random two-phase medium on 512² voxels, computes the fine reference, and runs three coarse models
with 64² unknowns through the same solver with the same time-step rule:

```text
contrast 10, correlation length 10 voxels = 1.25 coarse cells, 64^2 unknowns
  learned operator (ElastOp)       error   1.20 %   last frame   1.68 %
  stiffness sampled at the nodes   error   8.41 %   last frame  12.63 %
  filtered log-stiffness           error   6.57 %   last frame   9.91 %
```

In your own code:

```python
import sys; sys.path.insert(0, "elastop")
import torch
from op import spectral as S
from op.model import tight_speed
from weights import load

model, cfg = load("2d-n64-p2")                 # network and its configuration
s = ...                                        # [B, 1, 512, 512]: log Young's modulus of the fine medium
with torch.no_grad():
    C, _ = model(s)                            # predicted operator: SPD stiffness on 128^2 nodes
    c = tight_speed(C, None, 64)               # time step at 60 % of the stability limit of this operator
    y = S.rollout_fast(u0, v0, C, None, frames, dt_frame, c, force=q, f0=f0)   # [B, frames, 4, 64, 64]: (v, u)
```

## Weights

The weights are on the Hugging Face Hub: [huggingface.co/Shikun/ElastOp](https://huggingface.co/Shikun/ElastOp). Each model is a
folder with `model.safetensors` and `config.json`; `weights.load(name)` downloads it on first use.

| Name | Grids (unknowns / stiffness) | Test error | Note |
|---|---|---|---|
| `2d-n64-p2` | 64² / 128² | 0.96 % | default model of the paper |
| `2d-n64-p2-seed1`, `2d-n64-p2-seed2` | 64² / 128² | 0.95 %, 0.95 % | other random seeds |
| `2d-n64-p1.5` | 64² / 96² | 1.08 % | cheaper per time step |
| `2d-n64-p1.25` | 64² / 80² | 1.31 % | cheapest |
| `2d-n64-p1` | 64² / 64² | 2.66 % | ablation: stiffness on the solution grid |
| `2d-n32-p2` | 32² / 64² | 3.34 % | second solution grid |
| `3d-n32-p1.5` | 32³ / 48³ | 1.08 % | default three-dimensional model |
| `3d-n32-p1.25` | 32³ / 40³ | 1.15 % | |

All two-dimensional models read a 512² stiffness map (8 or 16 voxels per coarse cell), the three-dimensional
ones a 128³ map. The networks are convolutional with periodic padding and accept larger periodic domains at the
same resolution. `python scripts/download_weights.py` writes the models into `runs/<run>/`, the layout that the
evaluation scripts expect.

## Repository layout

```text
elastop/op/        two dimensions
  spectral.py        differentiable pseudo-spectral leapfrog solver, operator forms (QuadOp: stiffness on a finer grid)
  model.py           the network and the SPD parameterization; time-step rule
  train.py           training through the solver on short windows
  evaluate.py        test split and suites, next to the classical rules
  classical.py       classical coefficient rules (sampling, averages, cell problems, non-periodic homogenization)
  ceiling.py         Galerkin and static-condensation references (no learning)
  static_eval.py     static equilibrium and effective stiffness with a wave-trained operator
  pareto.py          error against operation count; energy.py: energy conservation; interface.py: predicted matrices
  gen_src.py, gen_suite.py   reference data: training corpus and test suites
  field_baseline.py  FNO and U-Net baselines; phase_baseline.py: fine-tuned Poseidon baseline
elastop/op3/       three dimensions (same structure)
elastop/solid/     model and loss of the fine-tuned Poseidon baseline
elastop/weights.py registry and loader of the released weights
scripts/           download_weights.py, download_data.py, export_weights.py
examples/          quickstart.py
configs/           training arguments of every released model
docs/              reproduce.md (data, training and evaluation commands of the paper), data_format.md
tests/             structural tests (SPD stiffness, symmetric operator, energy conservation)
```

## Reproducing the paper

[docs/reproduce.md](docs/reproduce.md) lists the commands that generate the data, train every model and produce
each table. The reference data of the paper (training corpus and all test sets, 37 GB) are hosted at
[huggingface.co/datasets/Shikun/ElastOp-data](https://huggingface.co/datasets/Shikun/ElastOp-data):

```bash
python scripts/download_data.py                  # everything, into data/op and data/op3
python scripts/download_data.py --sets suites    # two-dimensional test suites only, 4 GB
```

The generators reproduce the data as well; they are deterministic for a given seed and device type.

## Citation

```bibtex
@unpublished{chen2026elastop,
  author = {Chen, Shikun},
  title  = {A foundation model that predicts coarse operators for waves and equilibrium in heterogeneous elastic solids},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

## License and acknowledgments

MIT, see [LICENSE](LICENSE). The field-model baselines build on
[neuraloperator](https://github.com/neuraloperator/neuraloperator), [Poseidon](https://github.com/camlab-ethz/poseidon)
and [PHASE](https://github.com/PHASE-MHD/PHASE); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
