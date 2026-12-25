"""Energy of the coarse solution after the source has stopped (long-horizon suite).

For an operator model the discrete energy E = 1/2 <v, v> + 1/2 <strain(u), C strain(u)> with its own symmetric
positive operator is conserved by the leapfrog scheme up to a bounded oscillation of second order in the time step.
Reported per model: largest relative deviation of E from its value at the first source-free frame, and the net
change at the last frame.  Field-predicting models have no operator; their states can be measured with the
operator of a given run (`--measure`) by op/eval_field.py.
"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D, classical as K
from op.model import CoeffNet, tight_speed

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="*", default=[]); p.add_argument("--suite", default="data/op/suite_long"); p.add_argument("--split", default="all"); p.add_argument("--device", default="cuda:0")
p.add_argument("--nc", type=int, default=64); p.add_argument("--rules", nargs="*", default=["point-sampled", "low-pass log"]); p.add_argument("--batch", type=int, default=8)
p.add_argument("--t_free", type=float, default=3.0, help="time after which the source is negligible (Ricker pulse centred at 1.2 / f0, f0 >= 1)"); p.add_argument("--out", default="")
a = p.parse_args()
dev = a.device
models = {}
for r in a.runs:
    cfg = json.load(open(f"runs/{r}/log.json"))["args"]
    m = CoeffNet(factor=cfg["nf"] // cfg["nc"], density=not cfg["no_density"], anisotropic=not cfg["isotropic"], stencil=cfg.get("stencil", 1), quad=cfg.get("quad", 1), cgrid=cfg.get("cgrid", 0)).to(dev)
    m.load_state_dict(torch.load(f"runs/{r}/best.pt", map_location=dev)); models[r] = m.eval()
ds = D.SourceSet([a.suite], a.split)
nf = int(ds.meta[0]["nf"]); nc = a.nc; r = nf // nc; T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
k0 = int(a.t_free / dtf) + 1


def energy(y, C, ri):
    """y [B, frames, 4, n, n] (v, u) -> [B, frames]; unit density when ri is None"""
    out = []
    for i in range(y.shape[1]):
        v, e = y[:, i, :2], S.grad(y[:, i, 2:])
        kin = 0.5 * (v * v / (1.0 if ri is None else ri)).flatten(2).mean(2).sum(1)                     # sum over components, mean over space
        out.append(kin + 0.5 * (e * S.stress(e, C)).flatten(2).mean(2).sum(1))
    return torch.stack(out, 1)


acc = {}
with torch.no_grad():
    for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=2):
        s = b["s"].to(dev); ref = S.lowpass(b["fields"].to(dev), nc); force = S.lowpass(b["force"].to(dev), nc); f0 = b["f0"].to(dev)
        one = torch.ones(s.shape[0], 1, nc, nc, device=dev)
        cand = {k: m(s) for k, m in models.items()}
        cand.update({k: (K.RULES[k](s, r), one) for k in a.rules})
        for k, (C, ri) in cand.items():
            y = (S.rollout_fast if ri is None else S.rollout)(ref[:, 0, 2:], ref[:, 0, :2], C, ri, T, dtf, tight_speed(C, ri, nc), force=force, f0=f0)
            acc.setdefault(k, []).append(energy(y[:, k0 - 1:], C, ri).cpu())
            if k in models:                                               # the low-passed fine reference, measured with the same operator
                acc.setdefault(f"reference, measured with {k}", []).append(energy(ref[:, k0:], C, ri).cpu())
print(f"{a.suite}: {len(ds)} trajectories, {T} frames, source-free from frame {k0} (t = {k0 * dtf:.2f}): largest |E / E0 - 1|, E(end) / E0 - 1 (mean over trajectories; worst trajectory)")
out = {}
for k, v in acc.items():
    E = torch.cat(v); rel = E / E[:, :1] - 1.0
    out[k] = {"max_dev_mean": rel.abs().amax(1).mean().item(), "max_dev_worst": rel.abs().amax().item(), "net_mean": rel[:, -1].mean().item(), "net_worst": rel[:, -1].abs().amax().item()}
    print(f"    {k:38s} {out[k]['max_dev_mean']:.2e}, {out[k]['net_mean']:+.2e}   (worst {out[k]['max_dev_worst']:.2e}, {out[k]['net_worst']:.2e})")
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
