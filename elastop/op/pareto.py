"""Accuracy against cost on the unseen media: classical coefficient rules on coarse grids of 64, 128 and 256 nodes
and the trained operator-predicting models, all compared on the 64 grid against the low-passed fine reference.
Cost: measured solver time per trajectory (coefficients given) and the nominal work, nodes x transforms x steps."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D, classical as K
from op.model import CoeffNet, wave_speed, tight_speed

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="*", default=[]); p.add_argument("--data", nargs="+", required=True); p.add_argument("--split", default="val"); p.add_argument("--device", default="cuda:0")
p.add_argument("--grids", type=int, nargs="+", default=[64, 128, 256]); p.add_argument("--rules", nargs="*", default=["point-sampled", "low-pass log", "non-periodic homogenisation, Gauss 0.35"])
p.add_argument("--batch", type=int, default=8); p.add_argument("--out", default=""); p.add_argument("--nc", type=int, default=64, help="grid on which all models are compared"); p.add_argument("--tight", action="store_true", help="time step at 60 % of the stability limit of each operator")
a = p.parse_args()
dev, nc = a.device, a.nc
models = {}
for r in a.runs:
    cfg = json.load(open(f"runs/{r}/log.json"))["args"]
    m = CoeffNet(factor=cfg["nf"] // cfg["nc"], density=not cfg["no_density"], anisotropic=not cfg["isotropic"], stencil=cfg.get("stencil", 1), quad=cfg.get("quad", 1), cgrid=cfg.get("cgrid", 0)).to(dev)
    m.load_state_dict(torch.load(f"runs/{r}/best.pt", map_location=dev)); models[r] = (m.eval(), cfg["nc"])
ds = D.SourceSet(a.data, a.split); T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
acc, sec, steps = {}, {}, {}
with torch.no_grad():
    for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=2):
        s = b["s"].to(dev); ref = S.lowpass(b["fields"].to(dev), nc); f0 = b["f0"].to(dev); force = b["force"].to(dev); B = s.shape[0]
        sc = (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
        cand = {k: (m(s), n) for k, (m, n) in models.items()}
        for n in a.grids:
            for k in a.rules:
                try:
                    cand[f"{k} @{n}"] = ((K.RULES[k](s, s.shape[-1] // n) if s.shape[-1] % n == 0 else S.iso(*S.lame(torch.exp(S.lowpass(s, n)))), None), n)   # grids that do not divide the fine grid: low-passed log stiffness only
                except Exception as e:                                           # a rule that does not exist on this grid
                    print("skipped", k, n, repr(e)[:100], flush=True)
        for k, ((C, ri), n) in cand.items():
            z = torch.zeros(B, 2, n, n, device=dev); cm = tight_speed(C, ri, n) if a.tight else wave_speed(C, ri)
            torch.cuda.synchronize(); t0 = time.time()
            y = (S.rollout_fast if ri is None else S.rollout)(z, z, C, ri, T, dtf, cm, force=S.lowpass(force, n), f0=f0, keep=lambda q: S.lowpass(q, nc))
            torch.cuda.synchronize(); sec[k] = sec.get(k, 0.0) + time.time() - t0; steps[k] = S.steps_per_frame(n, cm, dtf) * T
            acc.setdefault(k, []).append((0.5 * ((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu())
res = {k: torch.cat(v) for k, v in acc.items()}
out = {k: {"mean": v.mean().item(), "final": v[:, -1].mean().item(), "seconds_per_trajectory": sec[k] / len(ds), "steps_last_batch": steps[k]} for k, v in res.items()}
print(f"{len(ds)} trajectories, error on the {nc} grid: mean over frames (final frame) | solver seconds per trajectory | time steps (last batch)", flush=True)
for k, v in out.items():
    print(f"    {k:48s} {v['mean']:.4f} ({v['final']:.4f})   {v['seconds_per_trajectory']:.3f} s   {v['steps_last_batch']}", flush=True)
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
