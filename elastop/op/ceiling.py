"""How good can a coarse model be?  Two exact reference points on the coarse Fourier space (no learning):

  Galerkin   u_c'' = -P K I u_c + f_c            the fine operator applied to band-limited fields
  Schur      u_c'' = -P K (I u_c + w) + f_c      with the sub-grid field w in quasi-static equilibrium, Q K (I u_c + w) = 0

K = -div C grad on the fine grid, I = Fourier interpolation, P = low-pass, Q = 1 - I P.  The Schur model is the
ideal coarse stiffness operator when the sub-grid modes are fast against the loading; it equals G^T C_eff G with a
symmetric positive, non-local C_eff acting on the coarse strain, the form a learned coarse operator can aim at.
The sub-grid problem is solved by conjugate gradients preconditioned with the constant-medium operator.
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D
from op.model import CoeffNet, wave_speed

p = argparse.ArgumentParser()
p.add_argument("--data", nargs="+", required=True); p.add_argument("--device", default="cuda:0"); p.add_argument("--nc", type=int, default=64); p.add_argument("--nf", type=int, default=512)
p.add_argument("--count", type=int, default=16); p.add_argument("--batch", type=int, default=8); p.add_argument("--tol", type=float, default=1e-4); p.add_argument("--run", default="op64")
p.add_argument("--split", default="val"); p.add_argument("--stride", type=int, default=6); p.add_argument("--max_cg", type=int, default=60); p.add_argument("--out", default="")
a = p.parse_args()
dev = a.device
ds = D.SourceSet(a.data, a.split)
ds.items = ds.items[::a.stride][:a.count]
T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
model = None
if a.run:
    cfg = json.load(open(f"runs/{a.run}/log.json"))["args"]
    model = CoeffNet(factor=a.nf // a.nc, density=not cfg["no_density"], anisotropic=not cfg["isotropic"], stencil=cfg.get("stencil", 1), quad=cfg.get("quad", 1)).to(dev)
    model.load_state_dict(torch.load(f"runs/{a.run}/best.pt", map_location=dev)); model.eval()
I = lambda q: S.upsample(q, a.nf)
P = lambda q: S.lowpass(q, a.nc)
Qp = lambda q: q - I(P(q))


def precond(n, lam0, mu0):
    kx, ky = S.waves(n, torch.float32, dev)
    k2 = kx ** 2 + ky ** 2; ok = k2 > 0; k2s = torch.where(ok, k2, torch.ones_like(k2)); c = (lam0 + mu0) / (lam0 + 2 * mu0)

    def apply(r):
        R = torch.fft.fft2(r); kr = (kx * R[:, 0] + ky * R[:, 1]) / k2s
        out = torch.stack([R[:, 0] - c * kx * kr, R[:, 1] - c * ky * kr], 1) / (mu0 * k2s) * ok
        return torch.fft.ifft2(out).real
    return apply


def run(kind, lam, mu, force, f0, cmax, u, v):
    """leapfrog on the coarse space with the Galerkin or Schur acceleration; returns [B, T, 4, nc, nc] and CG iterations per step"""
    K = lambda q: -S.div(S.stress(S.grad(q), (lam, mu)))
    M = precond(a.nf, *S.lame(torch.ones((), device=dev)))
    dot = lambda x, y: (x * y).flatten(1).sum(1)
    w = torch.zeros(lam.shape[0], 2, a.nf, a.nf, device=dev); its = [0, 0]

    def sub(uc):
        """sub-grid field in equilibrium with the coarse field (warm-started from the previous call)"""
        nonlocal w
        b = -Qp(K(I(uc))); r = b - Qp(K(w)); z = Qp(M(r)); d = z.clone(); rz = dot(r, z); b2 = dot(b, b).clamp_min(1e-30)
        for it in range(a.max_cg):
            if (dot(r, r) / b2).amax() < a.tol ** 2:
                break
            Ad = Qp(K(d)); al = (rz / dot(d, Ad).clamp_min(1e-30)).view(-1, 1, 1, 1)
            w = w + al * d; r = r - al * Ad; z = Qp(M(r)); rn = dot(r, z)
            d = z + (rn / rz.clamp_min(1e-30)).view(-1, 1, 1, 1) * d; rz = rn
            its[0] += 1
        its[1] += 1
        return w

    def acc(uc, t):
        fine = I(uc) + (sub(uc) if kind == "Schur" else 0.0)
        return -P(K(fine)) + force * S.ricker(t, f0)
    n_sub = S.steps_per_frame(a.nc, cmax, dtf); dt = dtf / n_sub
    out, t, vh = [], 0.0, v + 0.5 * dt * acc(u, 0.0)
    for k in range(T):
        for s in range(n_sub):
            u = u + dt * vh; t = t + dt; g = acc(u, t)
            if s == n_sub - 1:
                out.append(torch.cat([vh + 0.5 * dt * g, u], 1))
            vh = vh + dt * g
        if kind == "Schur" and k % 5 == 0:
            print(f"    frame {k + 1}/{T}, {n_sub} steps per frame, CG iterations per step so far {its[0] / max(1, its[1]):.1f}, {time.time() - t0:.0f}s", flush=True)
    return torch.stack(out, 1), its[0] / max(1, its[1])


res, t0 = {}, time.time()
with torch.no_grad():
    for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False):
        s = b["s"].to(dev); ref = P(b["fields"].to(dev)); force = P(b["force"].to(dev)); f0 = b["f0"].to(dev)
        sc = (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
        err = lambda y: (0.5 * ((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu()
        lam, mu = S.lame(torch.exp(s)); cmax = (lam + 2 * mu).amax().sqrt().item()
        u0, v0 = ref[:, 0, 2:], ref[:, 0, :2]; one = torch.ones(s.shape[0], 1, a.nc, a.nc, device=dev)
        for k, (C, ri) in (({f"learned ({a.run})": model(s)} if model else {}) | {"point-sampled": (S.iso(*S.lame(torch.exp(s[..., ::a.nf // a.nc, ::a.nf // a.nc]))), one)}).items():
            res.setdefault(k, []).append(err((S.rollout_fast if ri is None else S.rollout)(u0, v0, C, ri, T, dtf, wave_speed(C, ri), force=force, f0=f0)))
        for kind in ("Galerkin", "Schur"):
            y, its = run(kind, lam, mu, force, f0, cmax, u0, v0)
            res.setdefault(kind, []).append(err(y))
            print(f"  {kind}: {time.time() - t0:.0f}s, CG iterations per step {its:.1f}", flush=True)
        print(f"{sum(len(q) for q in res['Schur'])}/{len(ds)}  " + ", ".join(f"{k} {torch.cat(v).mean():.4f}" for k, v in res.items()), flush=True)
print(f"\ncoarse grid {a.nc}^2, {len(ds)} trajectories on unseen media: mean over frames (final frame)")
for k, v in res.items():
    v = torch.cat(v); print(f"  {k:18s} {v.mean():.4f} ({v[:, -1].mean():.4f})")
print("per trajectory (contrast: " + ", ".join(res) + ")")
kap = [float(ds[i]["kappa"]) for i in range(len(ds))]
for i in range(len(ds)):
    print(f"  {kap[i]:5.1f}: " + "  ".join(f"{torch.cat(v)[i].mean():.4f}" for v in res.values()))
if a.out:
    json.dump({k: torch.cat(v).mean(1).tolist() for k, v in res.items()} | {"kappa": kap}, open(a.out, "w"))
