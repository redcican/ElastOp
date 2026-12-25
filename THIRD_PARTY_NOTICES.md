# Third-party notices

The method, the solver, the data generators, the classical rules and the evaluation in `elastop/op` and
`elastop/op3` are original code of this repository. The field-model baselines use the following third-party work.

## PHASE

`elastop/solid/phase_patched.py` is generated from the MIT-licensed
[PHASE repository](https://github.com/PHASE-MHD/PHASE), commit `47b6a5f`
(`src/phase/models/scot_mhd.py` and `scot_mhd_gated_re.py`, concatenated; the edits are listed at the top of the
file). It is used only by the fine-tuned Poseidon baseline (`elastop/op/phase_baseline.py`). The following notice
applies to that file:

```text
MIT License

Copyright (c) 2026 Anonymous Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Poseidon

The fine-tuned Poseidon baseline imports the `scOT` package of
[Poseidon](https://github.com/camlab-ethz/poseidon) (Herde et al., NeurIPS 2024) and starts from its pretrained
weights. Neither the code nor the weights of Poseidon are part of this repository; they are obtained from their
authors under their own terms (see `docs/reproduce.md`).

## neuraloperator

The FNO baselines import `neuralop.models.FNO` from the MIT-licensed
[neuraloperator](https://github.com/neuraloperator/neuraloperator) package, which is installed separately.
