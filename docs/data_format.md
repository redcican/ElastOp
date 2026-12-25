# Data format

Every corpus part and every test suite is a folder with four files, written by `elastop/op/gen_src.py`,
`elastop/op/gen_suite.py` (two dimensions) or `elastop/op3/gen.py` (three dimensions).

| File | Two dimensions | Three dimensions |
|---|---|---|
| `fields.npy` | `[N, frames + 1, 128, 128, 4]`: `(v_x, v_y, u_x, u_y)`, float32 | `[N, frames + 1, 32, 32, 32, 6]`: `(v, u)`, float32 |
| `medium.npy` | `[N / 2, nf, nf]`, float16 | `[N / 2, nf, nf, nf]`, float16 |
| `force.npy` | `[N, 128, 128, 2]`, float32 | `[N, 32, 32, 32, 3]`, float32 |
| `meta.npz` | per trajectory: `kappa`, `f0`, `ell`, `frac`, `sign`, `width`, `impact`; `t_total`, `nf`, `per`, `done` (and `domain`, `load`, `media` for suites) | the same, with `levels` |

- `fields.npy` holds the fine reference after a low-pass filter to the stored grid; frame 0 is the initial state
  (rest, except in `data/op/suite_velocity`, which starts from a band-limited velocity without a force).
  The evaluation filters it further to the solution grid of the model.
- `medium.npy` holds the map `m` in (-1, 1); Young's modulus is `kappa ** (m / 2)`, i.e. the log-stiffness map
  read by the network is `s = 0.5 * log(kappa) * m`. Poisson's ratio is 0.3 and the density is one.
- Each medium is paired with `per = 2` loads; trajectory `i` belongs to medium `i // 2`.
- `force.npy` is the spatial pattern `q(x)` of the body force `q(x) g(t)`, with a Ricker wavelet `g` of peak
  frequency `f0` and delay `1.2 / f0`. The pattern has zero mean and unit root mean square.
- Strain and stress are in Mandel notation, `(e_xx, e_yy, sqrt(2) e_xy)`; the first spatial axis is `x`.
- The split into training, validation and test media (90 / 5 / 5 %) is by medium and is drawn in
  `elastop/op/data.py` with a seed that depends on the position of the part in the list of parts. Open a part
  with `data.part(path, split)` or the whole corpus `data.CORPUS` in its order to obtain the split of the paper.
- A domain of `L x L` unit cells is stored in scaled coordinates on the unit cell (`domain = L` in `meta.npz`);
  the stored medium is the physical one, and the evaluation divides the predicted stiffness by `L ** 2`.
