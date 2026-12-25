"""Static condensation of the sub-grid Fourier modes (the ideal quasi-static coarse stiffness operator) and how
compactly it can be represented.

Condenser(s, nc).force(u_c) returns K_eff u_c = P K (I u_c + w), with the sub-grid displacement w in equilibrium
(Q K (I u_c + w) = 0); one preconditioned CG solve on the fine grid per call.  These actions are exact labels for
a coarse operator, obtained without any time stepping.

Script: for a few unseen media, fit the symmetric positive semi-definite stencil operator sigma = A^T A eps (op/
spectral.py::StencilOp) of stencil width k = 1, 3, 5 directly to such labels (no network; a ceiling for what a
network with that output can reach), then run the wave problems of the corpus with it.
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S


class Condenser:
    def __init__(self, s, nc, tol=1e-4, max_cg=100):
        """s [M,1,nf,nf] log Young modulus of M media"""
        self.nf, self.nc, self.tol, self.max_cg, dev = s.shape[-1], nc, tol, max_cg, s.device
        self.lam, self.mu = S.lame(torch.exp(s))
        kx, ky = S.waves(self.nf, s.dtype, dev)
        k2 = kx ** 2 + ky ** 2; self.ok = k2 > 0; self.k2 = torch.where(self.ok, k2, torch.ones_like(k2)); self.kx, self.ky = kx, ky
        lam0, mu0 = S.lame(torch.ones((), device=dev, dtype=s.dtype)); self.c, self.mu0 = (lam0 + mu0) / (lam0 + 2 * mu0), mu0
        self.iters = 0

    def I(self, q): return S.upsample(q, self.nf)
    def P(self, q): return S.lowpass(q, self.nc)
    def Q(self, q): return q - self.I(self.P(q))
    def K(self, q, lam, mu): return -S.div(S.stress(S.grad(q), (lam, mu)))

    def M(self, r):
        R = torch.fft.fft2(r); kr = (self.kx * R[:, 0] + self.ky * R[:, 1]) / self.k2
        return torch.fft.ifft2(torch.stack([R[:, 0] - self.c * self.kx * kr, R[:, 1] - self.c * self.ky * kr], 1) / (self.mu0 * self.k2) * self.ok).real

    @torch.no_grad()
    def force(self, uc, medium=None, w0=None, return_w=False):
        """uc [B,2,nc,nc]; medium: index tensor [B] into the media (default: one probe per medium, in order)"""
        lam, mu = (self.lam, self.mu) if medium is None else (self.lam[medium], self.mu[medium])
        dot = lambda x, y: (x * y).flatten(1).sum(1)
        fu = self.K(self.I(uc), lam, mu)
        b = -self.Q(fu); w = torch.zeros_like(b) if w0 is None else w0
        r = b - self.Q(self.K(w, lam, mu)) if w0 is not None else b.clone()
        z = self.Q(self.M(r)); d = z.clone(); rz = dot(r, z); b2 = dot(b, b).clamp_min(1e-30)
        for _ in range(self.max_cg):
            active = dot(r, r) / b2 >= self.tol ** 2                             # converged samples are frozen
            if not active.any():
                break
            Ad = self.Q(self.K(d, lam, mu)); zero = torch.zeros_like(rz)
            al = torch.where(active, rz / dot(d, Ad).clamp_min(1e-30), zero).view(-1, 1, 1, 1)
            w = w + al * d; r = r - al * Ad; z = self.Q(self.M(r)); rn = dot(r, z)
            d = z + torch.where(active, rn / rz.clamp_min(1e-30), zero).view(-1, 1, 1, 1) * d; rz = rn; self.iters += 1
        f = self.P(fu + self.K(w, lam, mu))
        return (f, w) if return_w else f


def probes(n, nc, gen, device, cuts=(2, 4, 8, 16, 31)):
    """random coarse displacement fields [n,2,nc,nc], band-limited at a cut-off cycling through `cuts`, zero mean, unit rms"""
    k = torch.fft.fftfreq(nc, d=1.0 / nc, device=device); kk = (k.view(-1, 1) ** 2 + k.view(1, -1) ** 2).sqrt()
    kc = torch.tensor([cuts[i % len(cuts)] for i in range(n)], device=device, dtype=torch.float32)
    mask = ((kk.unsqueeze(0) <= kc.view(-1, 1, 1)) & (kk.unsqueeze(0) > 0) & (kk.unsqueeze(0) < nc // 2)).unsqueeze(1)
    g = torch.fft.ifft2(torch.fft.fft2(torch.randn(n, 2, nc, nc, device=device, generator=gen)) * mask).real
    return g / g.flatten(1).std(dim=1).view(-1, 1, 1, 1), kc


def energy_weight(nc, device, power=1):
    """multiplier |k|^-power on the coarse grid.  power 1: a force residual becomes an energy-norm residual;
    power 2: it becomes the displacement it would cause in a homogeneous medium, so the error measured is that of
    the preconditioned operator K0^-1 K, whose spectrum sets the frequencies of the coarse model."""
    k = 2 * math.pi * torch.fft.fftfreq(nc, d=1.0 / nc, device=device); kk = (k.view(-1, 1) ** 2 + k.view(1, -1) ** 2).sqrt()
    w = torch.where(kk > 0, kk.clamp_min(1e-9) ** -power, torch.zeros_like(kk))
    return lambda f: torch.fft.ifft2(torch.fft.fft2(f) * w).real


def coarse_force(u, C):
    return -S.div(S.stress(S.grad(u), C))


if __name__ == "__main__":
    from op import data as D
    from op.model import wave_speed
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True); p.add_argument("--device", default="cuda:0"); p.add_argument("--nc", type=int, default=64); p.add_argument("--nf", type=int, default=512)
    p.add_argument("--count", type=int, default=4); p.add_argument("--stride", type=int, default=26); p.add_argument("--n_probe", type=int, default=320); p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--stencils", type=int, nargs="+", default=[1, 3, 5]); p.add_argument("--power", type=int, default=1); p.add_argument("--m", type=int, default=3); p.add_argument("--labels", default="")
    p.add_argument("--lr", type=float, default=3e-3); p.add_argument("--out", default="")
    a = p.parse_args()
    dev, r = a.device, a.nf // a.nc
    ds = D.SourceSet(a.data, "val"); ds.items = ds.items[::a.stride][:a.count]
    T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
    b = next(iter(torch.utils.data.DataLoader(ds, batch_size=a.count, shuffle=False)))
    s = b["s"].to(dev); ref = S.lowpass(b["fields"].to(dev), a.nc); force = S.lowpass(b["force"].to(dev), a.nc); f0 = b["f0"].to(dev)
    strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
    rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
    sc = (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
    err = lambda y: (0.5 * ((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).mean(1).cpu()
    M = s.shape[0]; cond = Condenser(s, a.nc); gen = torch.Generator(device=dev).manual_seed(0); t0 = time.time()
    # labels: n_probe training and 40 test probes per medium
    def labels(n):
        U, F, KC = [], [], []
        for i in range(0, n, 8):
            u, kc = probes(8 * M, a.nc, gen, dev); med = torch.arange(M, device=dev).repeat_interleave(8)
            U.append(u.view(M, 8, 2, a.nc, a.nc)); F.append(cond.force(u, med).view(M, 8, 2, a.nc, a.nc)); KC.append(kc.view(M, 8))
        return torch.cat(U, 1), torch.cat(F, 1), torch.cat(KC, 1)
    if a.labels and os.path.exists(a.labels):
        U, F, Ut, Ft, KCt = torch.load(a.labels, map_location=dev)
    else:
        U, F, _ = labels(a.n_probe); Ut, Ft, KCt = labels(40)
        if a.labels:
            torch.save((U, F, Ut, Ft, KCt), a.labels)
    assert torch.isfinite(F).all() and torch.isfinite(Ft).all()
    print(f"labels: {a.n_probe} + 40 probes for each of {M} media, {time.time() - t0:.0f}s, {cond.iters / ((a.n_probe + 40) / 8):.1f} CG iterations per solve", flush=True)
    W = energy_weight(a.nc, dev, a.power)
    def rel(A, k, U, F):
        """energy-norm relative error of the stencil operator per probe, [M, n]"""
        m, n = U.shape[:2]
        C = S.StencilOp(A.repeat_interleave(n, 0), k)
        d = W(coarse_force(U.flatten(0, 1), C) - F.flatten(0, 1)); return (d.flatten(1).norm(dim=1) / W(F.flatten(0, 1)).flatten(1).norm(dim=1)).view(m, n)
    lam, mu = S.lame(torch.exp(s[..., ::r, ::r])); C0 = S.iso(lam, mu)
    L = torch.linalg.cholesky(C0.permute(0, 3, 4, 1, 2))                                           # [M,n,n,3,3]
    one = torch.ones(M, 1, a.nc, a.nc, device=dev); z = torch.zeros_like(force)
    res = {"point-sampled": err(S.rollout(z, z, C0, one, T, dtf, wave_speed(C0, one), force=force, f0=f0)).tolist()}
    print("trajectory error, point-sampled:", " ".join(f"{q:.4f}" for q in res["point-sampled"]), flush=True)
    for k in a.stencils:
        K2 = k * k
        A0 = torch.zeros(M, a.m, 3, K2, a.nc, a.nc, device=dev); A0[:, :3, :, K2 // 2] = L.transpose(-1, -2).permute(0, 3, 4, 1, 2)
        if a.m > 3:                                                               # extra internal strain channels start small (zero would be a stationary point)
            A0[:, 3:] = 0.02 * torch.randn(M, a.m - 3, 3, K2, a.nc, a.nc, device=dev, generator=gen)
        A = A0.clone().requires_grad_(True)
        opt = torch.optim.Adam([A], lr=a.lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        for it in range(a.steps):
            idx = torch.randperm(a.n_probe, device=dev)[:64]
            loss = rel(A, k, U[:, idx], F[:, idx]).pow(2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if it % 500 == 0:
                print(f"    step {it}: operator loss {loss.item() ** 0.5:.4f}", flush=True)
        with torch.no_grad():
            e_tr, e_te = rel(A, k, U[:, :80], F[:, :80]).mean().item(), rel(A, k, Ut, Ft)
            by = {int(c): e_te[KCt == c].mean().item() for c in KCt.unique().tolist()}
            C = S.StencilOp(A.detach(), k)
            y = S.rollout(z, z, C, one, T, dtf, wave_speed(C, one), force=force, f0=f0); res[f"stencil {k}"] = err(y).tolist()
        print(f"stencil {k}x{k} ({time.time() - t0:.0f}s): operator error on training probes {e_tr:.4f}, on new probes by cut-off " + ", ".join(f"{c}: {v:.4f}" for c, v in by.items()) +
              " | trajectory error " + " ".join(f"{q:.4f}" for q in res[f"stencil {k}"]), flush=True)
    print("contrast: " + " ".join(f"{float(q):.1f}" for q in b["kappa"]))
    if a.out:
        json.dump(res, open(a.out, "w"))
