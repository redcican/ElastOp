# Reproducing the paper

All commands are run from the repository root. `PARTS` is the training corpus; the order of its parts matters,
since the split of a part into training, validation and test media is drawn with a seed that depends on its
position in the list (`elastop/op/data.py`).

```bash
PARTS="data/op/src_1 data/op/src_2 data/op/v2_levels data/op/v2_grf_a data/op/v2_smooth data/op/v2_smooth_b"
SUITES="data/op/suite_impact data/op/suite_disks data/op/suite_laminate data/op/suite_three data/op/suite_voronoi data/op/suite_contrast data/op/suite_sharp data/op/suite_contrast2 data/op/suite_long data/op/suite_domain2"
```

Hardware of the paper: two GPUs with 16 GB of memory. One process per GPU. Every training script takes
`--resume` and continues an interrupted run.

## 1. Reference data

The data of the paper are hosted at
[huggingface.co/datasets/Shikun/ElastOp-data](https://huggingface.co/datasets/Shikun/ElastOp-data) (37 GB);
`python scripts/download_data.py` writes them to `data/op` and `data/op3`, and the generation below can be
skipped. The groups `--sets corpus`, `suites` and `3d` download a part.

Two dimensions, fine grid 512², stored on 128² (28 GB in total; the corpus holds 3584 trajectories in 1792 media).

```bash
# two-phase media, contrast 1.5 to 20, correlation length 6 to 16 voxels
python elastop/op/gen_src.py --n 1024 --seed 1 --out data/op/src_1
python elastop/op/gen_src.py --n 1024 --seed 2 --out data/op/src_2
# wider ranges: contrast 1.5 to 50, correlation length 5 to 24, interface width 1.5 to 6, band-limited loads and impacts
G="python elastop/op/gen_suite.py --batch 8 --kappa 1.5 50 --ell 5 24 --width_range 1.5 6 --load mixed"
$G --n 768 --media levels --seed 3001 --out data/op/v2_levels
$G --n 384 --media grf    --seed 3002 --out data/op/v2_grf_a
$G --n 112 --media smooth --seed 3003 --out data/op/v2_smooth
$G --n 272 --media smooth --seed 3004 --out data/op/v2_smooth_b
```

Test suites (never used for training):

```bash
G="python elastop/op/gen_suite.py --batch 8"
$G --n 32 --load impact    --seed 2001 --out data/op/suite_impact
$G --n 32 --media disks    --seed 2003 --out data/op/suite_disks
$G --n 32 --media laminate --seed 2004 --out data/op/suite_laminate
$G --n 32 --media three    --seed 2005 --out data/op/suite_three
$G --n 32 --media voronoi  --seed 2006 --out data/op/suite_voronoi
$G --n 32 --kappa 30 50    --seed 2007 --out data/op/suite_contrast
$G --n 16 --t_total 12.8 --frames 100 --seed 2008 --out data/op/suite_long
$G --n 32 --width 1.5      --seed 2010 --out data/op/suite_sharp
$G --n 32 --kappa 50 100   --seed 2101 --out data/op/suite_contrast2
python elastop/op/gen_suite.py --batch 4 --n 16 --domain 2 --seed 2009 --out data/op/suite_domain2
python elastop/op/gen_suite.py --batch 2 --n 8  --domain 4 --seed 2102 --out data/op/suite_domain4
$G --n 32 --load velocity  --seed 2002 --out data/op/suite_velocity     # impulsive start (limit of static condensation)
```

Three dimensions, fine grid 128³, stored on 32³:

```bash
python elastop/op3/gen.py --n 400 --batch 4 --seed 4001 --out data/op3/src_1
python elastop/op3/gen.py --n 64  --batch 4 --seed 4010 --out data/op3/test_1
python elastop/op3/gen.py --n 16  --batch 4 --seed 4002 --media spheres --load source --out data/op3/suite_spheres
python elastop/op3/gen.py --n 16  --batch 4 --seed 4003 --media mix --load source --t_total 7.68 --frames 60 --out data/op3/suite_long
```

The generators draw their random numbers on the device (`--device`, default `cuda:0`); the corpus of the paper
was generated on GPUs. `data/op/v2_smooth` of the paper holds the first 112 trajectories of a run that was
started with `--n 384`; the random numbers of a batch depend on the seed and on the index of the batch only, so
`--n 112` gives the same trajectories. The hosted copy holds these 112 trajectories.

## 2. Training

```bash
# two dimensions, 64^2 unknowns (30 epochs, 4.1 h)
python elastop/op/train.py --name Q64     --data $PARTS --nc 64 --quad 2 --no_density --tight --epochs 30                 # p = 2, default
python elastop/op/train.py --name Q64_s1  --data $PARTS --nc 64 --quad 2 --no_density --tight --epochs 30 --seed 1
python elastop/op/train.py --name Q64_s2  --data $PARTS --nc 64 --quad 2 --no_density --tight --epochs 30 --seed 2
python elastop/op/train.py --name Q64c96s --data $PARTS --nc 64 --quad 2 --cgrid 96 --no_density --tight --epochs 30 --val_every 2   # p = 1.5
python elastop/op/train.py --name Q64c80s --data $PARTS --nc 64 --quad 2 --cgrid 80 --no_density --tight --epochs 30 --val_every 2   # p = 1.25
python elastop/op/train.py --name N64     --data $PARTS --nc 64 --no_density --tight --epochs 30                          # p = 1, per-node ablation
python elastop/op/train.py --name Q32     --data $PARTS --nc 32 --quad 2 --no_density --tight --epochs 30 --val_every 2   # 32^2 unknowns
python elastop/op/train.py --name Q64_f0.1 --data $PARTS --nc 64 --quad 2 --no_density --tight --epochs 150 --val_every 10 --frac 0.1   # data need: 10 % of the media, half the steps
# three dimensions, 32^3 unknowns (40 epochs, 5.6 h)
python elastop/op3/train.py --name Q3c48_e40 --data data/op3/src_1 --width 96 --depth 6 --window 4 --epochs 40 --val_every 2 --cgrid 48 --seed 0   # p = 1.5
python elastop/op3/train.py --name Q3c40_e40 --data data/op3/src_1 --width 96 --depth 6 --window 4 --epochs 40 --val_every 2 --cgrid 40 --seed 0   # p = 1.25
```

The arguments of every released model are in `configs/`. In place of training, `python scripts/download_weights.py`
writes the released weights to `runs/<name>/best.pt`.

## 3. Evaluation

```bash
# accuracy on unseen media: learned operators and the classical rules on the test split
python elastop/op/evaluate.py --runs Q64 N64 --suites $PARTS --split test --tight --out runs/test_Q64.json
python elastop/op/evaluate.py --runs Q64 --suites $PARTS --split test --tight --rules "homogenised" "homogenised 2x" "Voigt" "Reuss" "geometric" --out runs/test_rules.json
python elastop/op/evaluate.py --runs Q64c96s Q64c80s --suites $PARTS --split test --tight --rules --out runs/test_p.json
python elastop/op/evaluate.py --runs Q32 --suites $PARTS --split test --nc 32 --tight --out runs/test_Q32.json
# one operator, many problems: the suites
python elastop/op/evaluate.py --runs Q64 N64 --suites $SUITES --tight --out runs/eval_suites.json
python elastop/op/evaluate.py --runs Q64 N64 --suites data/op/suite_domain4 --tight --batch 2 --out runs/eval_domain4.json
# statics from the wave-trained operator; energy on the long horizon
python elastop/op/static_eval.py --runs Q64 --suites data/op/src_1 data/op/v2_levels data/op/v2_grf_a --split test --out runs/static_Q64.json
python elastop/op/energy.py --runs Q64 --out runs/energy_Q64.json
# references without learning: Galerkin model and static condensation (8 test trajectories; slower than the fine solve)
python elastop/op/ceiling.py --data $PARTS --split test --run Q64 --count 8 --stride 20 --batch 4 --tol 1e-3 --out runs/ceiling_Q64.json
python elastop/op/ceiling.py --data data/op/suite_velocity --split all --run Q64 --count 4 --stride 8 --batch 4 --tol 1e-3 --out runs/ceiling_velocity.json   # impulsive start
# closed-form rules on the coefficient grid and the predicted matrices at interfaces
python elastop/op/interface.py --run Q64 --out runs/interface_Q64.json
# error against operation count: classical solver on finer grids
python elastop/op/pareto.py --runs Q64 N64 Q64c96s Q64c80s --data $PARTS --split test --grids 64 72 80 88 96 112 128 --rules "low-pass log" --tight --out runs/pareto.json
python elastop/op/pareto.py --runs Q32 --data $PARTS --split test --nc 32 --grids 32 40 48 64 --rules "low-pass log" --tight --out runs/pareto_Q32.json
# three dimensions
for d in test_1 suite_spheres suite_long; do
  python elastop/op3/evaluate.py --runs Q3c48_e40 Q3c40_e40 --data data/op3/$d --split all --grids 32 --rules "low-pass log" --out runs/eval3_$d.json
done
python elastop/op3/evaluate.py --runs Q3c48_e40 --data data/op3/test_1 --split all --grids 32 36 38 40 44 48 --rules "low-pass log" --out runs/eval3_grids.json
python elastop/op3/ceiling.py --data data/op3/test_1 --split all --count 4 --stride 7 --out runs/ceiling3.json
```

`--tight` selects the time-step rule of the paper for every operator, classical or learned: 60 % of the
stability limit of that operator, obtained by power iteration. The three-dimensional scripts always use it.

## 4. Field-model baselines

```bash
pip install neuraloperator
python elastop/op/field_baseline.py --name F64_fno_direct --data $PARTS --mode direct --arch fno  --epochs 30
python elastop/op/field_baseline.py --name F64_fno_ar     --data $PARTS --mode ar     --arch fno  --epochs 20
python elastop/op/field_baseline.py --name F64_unet_ar80  --data $PARTS --mode ar     --arch unet --epochs 80 --val_every 8
python elastop/op/field_baseline.py --name F64_unet_ar80  --data $PARTS --mode ar --arch unet --eval_only --split test --suites $PARTS --out runs/base_unet_test.json
python elastop/op/field_baseline.py --name F64_unet_ar80  --data $PARTS --mode ar --arch unet --eval_only --split all --suites $SUITES --out runs/base_unet_suites.json
python elastop/op3/field_baseline.py --name fno3_ar    --data data/op3/src_1 --mode ar     --arch fno  --width 48 --epochs 30
python elastop/op3/field_baseline.py --name unet3_ar   --data data/op3/src_1 --mode ar     --arch unet --unet 32 64 128 --epochs 15 --val_every 3
python elastop/op3/field_baseline.py --name fno3_direct --data data/op3/src_1 --mode direct --arch fno --width 48 --epochs 30
```

The fine-tuned Poseidon baseline needs the `scOT` package of Poseidon on the Python path and downloads the
pretrained weights of the smallest model from the Hugging Face Hub on first use:

```bash
git clone https://github.com/camlab-ethz/poseidon external/poseidon
python elastop/op/phase_baseline.py --name F64_phase --data $PARTS --epochs 60 --val_every 4
python elastop/op/phase_baseline.py --name F64_phase --data $PARTS --eval_only --split test --suites $PARTS --out runs/base_poseidon_test.json
```

## 5. Numbers of the paper

On the 184 test trajectories: ElastOp 0.96 % (seeds 0.96, 0.95, 0.95), p = 1.5: 1.08 %, p = 1.25: 1.31 %,
per-node form 2.66 %, non-periodic homogenization 4.80 %, filtered log-stiffness 5.39 %, nodal sampling 7.66 %,
U-Net 2.67 % (80 epochs; 3.43 % with 40, 4.69 % with 20), autoregressive FNO 14.3 %, fine-tuned Poseidon 30.2 %, direct FNO 35.5 %. Static
condensation on 8 of these trajectories: 0.04 %. Three dimensions, 64 test trajectories: 1.08 % (p = 1.5),
1.15 % (p = 1.25), filtered log-stiffness 4.27 %. An evaluation of the released `2d-n64-p2` and `2d-n64-p1.5`
weights with the commands above reproduces the per-part errors of the paper to four decimal places; the last
digit can change between runs, since the power iteration for the time step starts from a random field.
