"""First-order corrector model on the coarse Fourier space (training-free reference).

Three static problems on the whole cell give the corrector displacements chi_j (response to unit mean strains).
The coarse motion is prolonged to the fine grid as  T u_c = I u_c + Q[chi : eps(I u_c)]  (two-scale ansatz used
without scale separation), and the coarse operator is the Galerkin one, K~ = T^T K T: symmetric, positive
semi-definite, an upper bound of the static-condensation (Schur) energy, exact for uniform strain.  Written out,
its energy is a strain-gradient energy of the coarse field, with coefficient fields built from chi and C.

This script applies T^T K T on the fine grid (cost is not the point here) to measure how much of the gap between
per-node coefficients and the Schur operator the first-order correctors close.
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D
from op.condense import Condenser


@torch.no_grad()
def correctors(cond, tol=1e-4, max_cg=300):
    """chi [M, 2, 3, nf, nf]: displacement fluctuation per unit Mandel strain component"""
    M, nf, dev = cond.lam.shape[0], cond.nf, cond.lam.device
    dot = lambda x, y: (x * y).flatten(1).sum(1)
    out = []
    for j in range(3):
        E = torch.zeros(M, 3, nf, nf, device=dev); E[:, j] = 1.0
        b = S.div(S.stress(E, (cond.lam, cond.mu)))                          # K chi = div(C E)
        x = torch.zeros_like(b); r = b.clone(); z = cond.M(r); d = z.clone(); rz = dot(r, z); b2 = dot(b, b).clamp_min(1e-30)
        for _ in range(max_cg):
            active = dot(r, r) / b2 >= tol ** 2
            if not active.any():
                break
            Ad = cond.K(d, cond.lam, cond.mu); zero = torch.zeros_like(rz)
            al = torch.where(active, rz / dot(d, Ad).clamp_min(1e-30), zero).view(-1, 1, 1, 1)
            x = x + al * d; r = r - al * Ad; z = cond.M(r); rn = dot(r, z)
            d = z + torch.where(active, rn / rz.clamp_min(1e-30), zero).view(-1, 1, 1, 1) * d; rz = rn
        out.append(x - x.mean(dim=(-2, -1), keepdim=True))
    return torch.stack(out, 2)


class CorrectorModel:
    def __init__(self, cond, chi, project=True):
        self.c, self.chi, self.project = cond, chi, project

    def T(self, uc):
        uf = self.c.I(uc); w = torch.einsum("bijxy,bjxy->bixy", self.chi, S.grad(uf))
        return uf + (self.c.Q(w) if self.project else w)

    def Tt(self, g):
        h = self.c.Q(g) if self.project else g
        return self.c.P(g - S.div(torch.einsum("bijxy,bixy->bjxy", self.chi, h)))

    def force(self, uc):
        return self.Tt(self.c.K(self.T(uc), self.c.lam, self.c.mu))


def leapfrog(acc, force, f0, nc, cmax, T, dtf):
    n_sub = S.steps_per_frame(nc, cmax, dtf); dt = dtf / n_sub
    u = torch.zeros_like(force); out, t = [], 0.0
    vh = 0.5 * dt * (acc(u) + force * S.ricker(0.0, f0))
    for k in range(T):
        for s in range(n_sub):
            u = u + dt * vh; t = t + dt; g = acc(u) + force * S.ricker(t, f0)
            if s == n_sub - 1:
                out.append(torch.cat([vh + 0.5 * dt * g, u], 1))
            vh = vh + dt * g
    return torch.stack(out, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True); p.add_argument("--device", default="cuda:0"); p.add_argument("--nc", type=int, default=64); p.add_argument("--nf", type=int, default=512)
    p.add_argument("--count", type=int, default=4); p.add_argument("--stride", type=int, default=26); p.add_argument("--batch", type=int, default=4); p.add_argument("--out", default="")
    a = p.parse_args()
    dev = a.device
    ds = D.SourceSet(a.data, "val"); ds.items = ds.items[::a.stride][:a.count]
    T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
    strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
    rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
    res, kap, t0 = {}, [], time.time()
    with torch.no_grad():
        for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False):
            s = b["s"].to(dev); ref = S.lowpass(b["fields"].to(dev), a.nc); force = S.lowpass(b["force"].to(dev), a.nc); f0 = b["f0"].to(dev); kap += b["kappa"].tolist()
            sc = (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
            err = lambda y: (0.5 * ((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu()
            cond = Condenser(s, a.nc); cmax = (cond.lam + 2 * cond.mu).amax().sqrt().item()
            chi = correctors(cond); t1 = time.time() - t0
            for name, proj in (("corrector", True), ("corrector, not projected", False)):
                m = CorrectorModel(cond, chi, proj)
                x = torch.randn_like(force)                                   # largest eigenvalue of T^T K T by power iteration, for the time step
                for _ in range(15):
                    x = x / x.flatten(1).norm(dim=1).view(-1, 1, 1, 1); x = m.force(x)
                cm = 1.15 * x.flatten(1).norm(dim=1).amax().sqrt().item() / (2.0 ** 0.5 * 3.141592653589793 * a.nc)
                print(f"  {name}: speed bound {cm:.2f} against {cmax:.2f} for the medium", flush=True)
                res.setdefault(name, []).append(err(leapfrog(lambda u: -m.force(u), force, f0, a.nc, max(cm, cmax), T, dtf)))
            res.setdefault("Galerkin", []).append(err(leapfrog(lambda u: -cond.P(cond.K(cond.I(u), cond.lam, cond.mu)), force, f0, a.nc, cmax, T, dtf)))
            print(f"{len(kap)}/{len(ds)}  {time.time() - t0:.0f}s (correctors {t1:.0f}s)  " + ", ".join(f"{k} {torch.cat(v).mean():.4f}" for k, v in res.items()), flush=True)
    print(f"\ncoarse grid {a.nc}^2, {len(ds)} trajectories on unseen media: mean over frames (final frame)")
    for k, v in res.items():
        v = torch.cat(v); print(f"  {k:26s} {v.mean():.4f} ({v[:, -1].mean():.4f})")
    print("per trajectory (contrast: " + ", ".join(res) + ")")
    for i in range(len(kap)):
        print(f"  {kap[i]:5.1f}: " + "  ".join(f"{torch.cat(v)[i].mean():.4f}" for v in res.values()))
    if a.out:
        json.dump({k: torch.cat(v).mean(1).tolist() for k, v in res.items()} | {"kappa": kap}, open(a.out, "w"))
