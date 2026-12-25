"""Full-trajectory errors of the classical coefficient rules (op/classical.py) on the unseen media, on a coarse grid."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D, classical as K
from op.model import wave_speed

p = argparse.ArgumentParser()
p.add_argument("--data", nargs="+", required=True); p.add_argument("--device", default="cpu"); p.add_argument("--nc", type=int, default=64); p.add_argument("--nf", type=int, default=512)
p.add_argument("--rules", nargs="+", default=list(K.RULES)); p.add_argument("--split", default="val"); p.add_argument("--batch", type=int, default=8); p.add_argument("--out", default="")
a = p.parse_args()
dev, r = a.device, a.nf // a.nc
ds = D.SourceSet(a.data, a.split)
T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
acc, cost, t0 = {k: [] for k in a.rules}, {k: 0.0 for k in a.rules}, time.time()
with torch.no_grad():
    for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=2):
        s = b["s"].to(dev); ref = S.lowpass(b["fields"].to(dev), a.nc); force = S.lowpass(b["force"].to(dev), a.nc); f0 = b["f0"].to(dev)
        sc = (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
        z = torch.zeros_like(ref[:, 0, :2]); one = torch.ones(s.shape[0], 1, a.nc, a.nc, device=dev)
        for k in a.rules:
            t1 = time.time(); C = K.RULES[k](s, r); cost[k] += time.time() - t1
            y = S.rollout(z, z, C, one, T, dtf, wave_speed(C, one), force=force, f0=f0)
            acc[k].append((0.5 * ((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu())
        print(f"{sum(len(q) for q in acc[a.rules[0]])}/{len(ds)}  {time.time() - t0:.0f}s  " + ", ".join(f"{k} {torch.cat(v).mean():.4f}" for k, v in acc.items()), flush=True)
res = {k: torch.cat(v) for k, v in acc.items()}
print(f"\ncoarse grid {a.nc}^2, {len(ds)} trajectories on unseen media: mean over frames (final frame) [time to build the coefficients per medium]")
for k, v in res.items():
    print(f"  {k:16s} {v.mean():.4f} ({v[:, -1].mean():.4f})   [{cost[k] / len(ds):.3f} s]")
if a.out:
    json.dump({k: {"mean": v.mean().item(), "final": v[:, -1].mean().item(), "per_sample": v.mean(1).tolist()} for k, v in res.items()}, open(a.out, "w"))
