"""Three dimensions: trained operator-predicting models and classical coefficient rules on several grids, compared
on the coarse grid against the low-passed fine reference, with solver time per trajectory.  One time-step rule for
all (a fixed fraction of the stability limit of each operator).  Works on a split of the corpus or on a test suite.
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op3 import spectral as S, data as D
from op3.model import CoeffNet3

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="*", default=[]); p.add_argument("--data", nargs="+", required=True); p.add_argument("--split", default="val"); p.add_argument("--device", default="cuda:0")
p.add_argument("--grids", type=int, nargs="+", default=[32, 64]); p.add_argument("--rules", nargs="*", default=["point-sampled", "low-pass log", "Voigt", "Reuss"])
p.add_argument("--nc", type=int, default=32); p.add_argument("--batch", type=int, default=2); p.add_argument("--safety", type=float, default=0.6); p.add_argument("--out", default=""); p.add_argument("--count", type=int, default=0, help="use only this many trajectories, evenly spaced"); p.add_argument("--dump", default="", help="npz for the figure: per-frame errors of every sample, and medium, reference and last-frame velocity of the first batch")
a = p.parse_args()
dev, nc = a.device, a.nc


def box(q, r):
    """mean over the r^3 fine voxels centred on each coarse node"""
    return torch.nn.functional.avg_pool3d(torch.roll(q, (r // 2,) * 3, S.D3), r)


def rule(name, s, n):
    nf = s.shape[-1]; r = nf // n
    if name == "low-pass log":
        return S.iso(*S.lame(torch.exp(S.lowpass(s, n))))
    if nf % n:
        return None
    if name == "point-sampled":
        return S.iso(*S.lame(torch.exp(s[..., ::r, ::r, ::r])))
    lam, mu = S.lame(torch.exp(s))
    if name == "Voigt":
        return S.iso(box(lam, r), box(mu, r))
    if name == "Reuss":                                      # harmonic means of bulk and shear modulus (isotropic phases)
        K = 1.0 / box(1.0 / (lam + 2.0 * mu / 3.0), r); G = 1.0 / box(1.0 / mu, r)
        return S.iso(K - 2.0 * G / 3.0, G)
    raise ValueError(name)


models = {}
for r in a.runs:
    cfg = json.load(open(f"runs/{r}/log.json"))["args"]
    m = CoeffNet3(factor=cfg["nf"] // cfg["nc"], quad=cfg["quad"], width=cfg["width"], depth=cfg["depth"], anisotropic=not cfg["isotropic"], cgrid=cfg.get("cgrid", 0)).to(dev)
    m.load_state_dict(torch.load(f"runs/{r}/best.pt", map_location=dev)); models[r] = (m.eval(), cfg["nc"])
ds = D.SourceSet3(a.data, a.split)
if a.count:
    ds.items = ds.items[::max(1, len(ds.items) // a.count)][:a.count]
T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
strain = lambda q: torch.stack([S.grad(q[:, i, 3:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
acc, sec, steps, net = {}, {}, {}, {}; fields = {}
sync = torch.cuda.synchronize if str(dev).startswith("cuda") else (lambda: None)       # timings on the CPU need no synchronisation
with torch.no_grad():
    for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=2):
        s, ref, force, f0 = b["s"].to(dev), S.lowpass(b["fields"].to(dev), nc), b["force"].to(dev), b["f0"].to(dev); B = s.shape[0]
        sc = (rms(ref[:, 1:, :3]), rms(strain(ref[:, 1:])))
        cand = {}
        for k, (m, n) in models.items():
            sync(); t0 = time.time(); C = m(s); sync(); net[k] = net.get(k, 0.0) + time.time() - t0
            cand[k] = (C, n)
        for n in a.grids:
            for k in a.rules:
                C = rule(k, s, n)
                if C is not None:
                    cand[f"{k} @{n}"] = (C, n)
        for k, (C, n) in cand.items():
            z = torch.zeros(B, 3, n, n, n, device=dev); cm = S.tight_speed(C, n, B, dev, safety=a.safety)
            sync(); t0 = time.time()
            y = S.rollout(z, z, C, T, dtf, cm, force=S.upsample(force, n) if n >= force.shape[-1] else S.lowpass(force, n), f0=f0, keep=lambda q: S.lowpass(q, nc))
            sync(); sec[k] = sec.get(k, 0.0) + time.time() - t0; steps[k] = S.steps_per_frame(n, cm, dtf) * T
            acc.setdefault(k, []).append((0.5 * ((y[:, :, :3] - ref[:, 1:, :3]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu())
            if a.dump and k not in fields:
                fields[k] = y[:, -1, :3].float().cpu().numpy(); fields["reference"] = ref[:, -1, :3].float().cpu().numpy(); fields["medium"] = s[:, 0].float().cpu().numpy(); fields["kappa"] = b["kappa"].numpy()
        print(f"  {sum(len(q) for q in acc[next(iter(acc))])}/{len(ds)}", flush=True)
res = {k: torch.cat(v) for k, v in acc.items()}
out = {k: {"mean": v.mean().item(), "final": v[:, -1].mean().item(), "seconds_per_trajectory": sec[k] / len(ds), "network_seconds_per_medium": net.get(k, 0.0) / len(ds), "steps_last_batch": steps[k],
           "per_sample": v.mean(1).tolist()} for k, v in res.items()}
print(f"{' '.join(a.data)} [{a.split}]: {len(ds)} trajectories, {T} frames, error on the {nc}^3 grid: mean over frames (final frame) | solver seconds per trajectory | time steps", flush=True)
for k, v in out.items():
    print(f"    {k:28s} {v['mean']:.4f} ({v['final']:.4f})   {v['seconds_per_trajectory']:.2f} s   {v['steps_last_batch']}", flush=True)
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
if a.dump:
    import numpy as np
    np.savez_compressed(a.dump, **{"frames/" + k: v.numpy() for k, v in res.items()}, **{"first/" + k: v for k, v in fields.items()})
