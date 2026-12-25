"""Three dimensions: Galerkin and static-condensation (Schur) coarse models, exact reference points without
learning (see op/ceiling.py).  The sub-grid field is solved by conjugate gradients on the fine grid, preconditioned
with the constant-medium operator and warm-started from the previous time step."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op3 import spectral as S, data as D

p = argparse.ArgumentParser()
p.add_argument("--data", nargs="+", required=True); p.add_argument("--split", default="val"); p.add_argument("--device", default="cuda:0"); p.add_argument("--nc", type=int, default=32)
p.add_argument("--count", type=int, default=4); p.add_argument("--stride", type=int, default=5); p.add_argument("--batch", type=int, default=2); p.add_argument("--tol", type=float, default=1e-3)
p.add_argument("--max_cg", type=int, default=60); p.add_argument("--kinds", nargs="+", default=["Galerkin", "Schur"]); p.add_argument("--out", default="")
a = p.parse_args()
dev, nc = a.device, a.nc
ds = D.SourceSet3(a.data, a.split); ds.items = ds.items[::a.stride][:a.count]
nf = int(ds.meta[0]["nf"]); T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
strain = lambda q: torch.stack([S.grad(q[:, i, 3:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
I = lambda q: S.upsample(q, nf)
P = lambda q: S.lowpass(q, nc)
Qp = lambda q: q - I(P(q))
V = lambda q: q.view(-1, 1, 1, 1, 1)


def precond():
    """K0^-1 for the unit medium (Fourier multiplier)"""
    x, y, z = S.waves(nf, torch.float32, dev); k = (x.imag, y.imag, z.imag); k2 = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
    ok = k2 > 0; k2s = torch.where(ok, k2, torch.ones_like(k2)); lam0, mu0 = S.lame(torch.ones((), device=dev)); c = (lam0 + mu0) / (lam0 + 2 * mu0)

    def apply(r):
        Rr = S.R(r); kr = (k[0] * Rr[:, 0] + k[1] * Rr[:, 1] + k[2] * Rr[:, 2]) / k2s
        return S.iR(torch.stack([Rr[:, i] - c * k[i] * kr for i in range(3)], 1) / (mu0 * k2s) * ok, nf)
    return apply


def run(kind, C, force, f0, cmax):
    K = lambda q: S.apply_K(q, C); M = precond()
    dot = lambda x, y: (x * y).flatten(1).sum(1)
    w = torch.zeros(force.shape[0], 3, nf, nf, nf, device=dev); its = [0, 0]

    def sub(uc):
        nonlocal w
        b = -Qp(K(I(uc))); r = b - Qp(K(w)); z = Qp(M(r)); d = z.clone(); rz = dot(r, z); b2 = dot(b, b).clamp_min(1e-30)
        for it in range(a.max_cg):
            if (dot(r, r) / b2).amax() < a.tol ** 2:
                break
            Ad = Qp(K(d)); al = V(rz / dot(d, Ad).clamp_min(1e-30))
            w = w + al * d; r = r - al * Ad; z = Qp(M(r)); rn = dot(r, z)
            d = z + V(rn / rz.clamp_min(1e-30)) * d; rz = rn; its[0] += 1
        its[1] += 1
        return w

    acc = lambda uc, t: -P(K(I(uc) + (sub(uc) if kind == "Schur" else 0.0))) + force * S.ricker(t, f0)
    n_sub = S.steps_per_frame(nc, cmax, dtf); dt = dtf / n_sub
    u = torch.zeros_like(force); out, t, vh = [], 0.0, 0.5 * dt * acc(u, 0.0)
    for k in range(T):
        for s in range(n_sub):
            u = u + dt * vh; t = t + dt; g = acc(u, t)
            if s == n_sub - 1:
                out.append(torch.cat([vh + 0.5 * dt * g, u], 1))
            vh = vh + dt * g
        if kind == "Schur" and k % 5 == 0:
            print(f"    frame {k + 1}/{T}, {n_sub} steps per frame, CG iterations per step {its[0] / max(1, its[1]):.1f}, {time.time() - t0:.0f}s", flush=True)
    return torch.stack(out, 1)


res, t0 = {}, time.time()
with torch.no_grad():
    for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False):
        s, ref, force, f0 = b["s"].to(dev), P(b["fields"].to(dev)), P(b["force"].to(dev)), b["f0"].to(dev); B = s.shape[0]
        sc = (rms(ref[:, 1:, :3]), rms(strain(ref[:, 1:])))
        err = lambda y: (0.5 * ((y[:, :, :3] - ref[:, 1:, :3]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu()
        C = S.lame(torch.exp(s)); z = torch.zeros_like(force)
        Cl = S.iso(*S.lame(torch.exp(S.lowpass(s, nc))))
        res.setdefault("low-pass log", []).append(err(S.rollout(z, z, Cl, T, dtf, S.tight_speed(Cl, nc, B, dev), force=force, f0=f0)))
        cmax = S.tight_speed(S.iso(*S.lame(torch.exp(s[..., ::nf // nc, ::nf // nc, ::nf // nc]))), nc, B, dev) * 1.3      # coarse operators are softer than the stiffest phase; margin for the Galerkin model
        for kind in a.kinds:
            res.setdefault(kind, []).append(err(run(kind, C, force, f0, cmax)))
            print(f"  {kind}: {time.time() - t0:.0f}s", flush=True)
        print(f"{sum(len(q) for q in res['low-pass log'])}/{len(ds)}  " + ", ".join(f"{k} {torch.cat(v).mean():.4f}" for k, v in res.items()), flush=True)
print(f"\ncoarse grid {nc}^3, {len(ds)} trajectories: mean over frames (final frame)")
for k, v in res.items():
    v = torch.cat(v); print(f"  {k:18s} {v.mean():.4f} ({v[:, -1].mean():.4f})")
kap = [float(ds[i]["kappa"]) for i in range(len(ds))]
print("per trajectory (contrast: " + ", ".join(res) + ")")
for i in range(len(ds)):
    print(f"  {kap[i]:5.1f}: " + "  ".join(f"{torch.cat(v)[i].mean():.4f}" for v in res.values()))
if a.out:
    json.dump({k: torch.cat(v).mean(1).tolist() for k, v in res.items()} | {"kappa": kap}, open(a.out, "w"))
