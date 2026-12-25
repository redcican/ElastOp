"""Static problems with an operator that was trained on waves only (zero-shot).

For every medium of a suite or split: (i) equilibrium under the stored body-force pattern, K u = f, error of the
coarse displacement and strain against the low-passed fine solution; (ii) the effective stiffness of the whole
cell (three unit mean strains), error against the fine FFT homogenisation.  The coarse problems use the stiffness
operator predicted by the network (or a classical rule) and are solved by conjugate gradients on the coarse grid.
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D, classical as K
from op.model import CoeffNet

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="*", default=[]); p.add_argument("--suites", nargs="+", required=True); p.add_argument("--split", default="all"); p.add_argument("--device", default="cuda:0")
p.add_argument("--nc", type=int, default=64); p.add_argument("--rules", nargs="*", default=["point-sampled", "low-pass log", "non-periodic homogenisation, Gauss 0.35"])
p.add_argument("--batch", type=int, default=4); p.add_argument("--out", default=""); p.add_argument("--dump", default="", help="npz for the figure: per-medium errors, effective stiffness of every model and of the fine medium, strain fields of the first batch")
a = p.parse_args()
dev, DT = a.device, torch.float64


def green(n):
    """K0^-1 of the unit reference medium on an n x n grid (Fourier multiplier), the preconditioner"""
    kx, ky = S.waves(n, DT, dev); k2 = kx ** 2 + ky ** 2; ok = k2 > 0; k2s = torch.where(ok, k2, torch.ones_like(k2))
    lam0, mu0 = S.lame(torch.ones((), device=dev, dtype=DT)); c = (lam0 + mu0) / (lam0 + 2 * mu0)

    def M(r):
        R = torch.fft.fft2(r); kr = (kx * R[:, 0] + ky * R[:, 1]) / k2s
        return torch.fft.ifft2(torch.stack([R[:, 0] - c * kx * kr, R[:, 1] - c * ky * kr], 1) / (mu0 * k2s) * ok).real
    return M


@torch.no_grad()
def pcg(A, b, M, tol=1e-6, max_it=600):
    dot = lambda x, y: (x * y).flatten(1).sum(1)
    x = torch.zeros_like(b); r = b.clone(); z = M(r); d = z.clone(); rz = dot(r, z); b2 = dot(b, b).clamp_min(1e-300)
    for it in range(max_it):
        act = dot(r, r) / b2 >= tol ** 2
        if not act.any():
            break
        Ad = A(d); zero = torch.zeros_like(rz)
        al = torch.where(act, rz / dot(d, Ad).clamp_min(1e-300), zero).view(-1, 1, 1, 1)
        x = x + al * d; r = r - al * Ad; z = M(r); rn = dot(r, z)
        d = z + torch.where(act, rn / rz.clamp_min(1e-300), zero).view(-1, 1, 1, 1) * d; rz = rn
    return x


def to64(C):
    if torch.is_tensor(C):
        return C.to(DT)
    if isinstance(C, S.QuadOp):
        return S.QuadOp(to64(C.C))
    return type(C)(C.A.to(DT), *([int(round(len(C.off) ** 0.5))] if hasattr(C, "off") else []))


def solve(C, f, n):
    """equilibrium displacement and the effective stiffness [B,3,3] of a medium given by lame fields (tuple) or an operator"""
    Kop = lambda q: -S.div(S.stress(S.grad(q), C)); M = green(n); B = f.shape[0]
    u = pcg(Kop, f, M)
    cols = []
    for j in range(3):
        E = torch.zeros(B, 3, n, n, device=dev, dtype=DT); E[:, j] = 1.0
        chi = pcg(Kop, S.div(S.stress(E, C)), M)
        cols.append(S.stress(E + S.grad(chi), C).mean(dim=(-2, -1)))
    return u, torch.stack(cols, 2)


models = {}
for r in a.runs:
    cfg = json.load(open(f"runs/{r}/log.json"))["args"]
    m = CoeffNet(factor=cfg["nf"] // cfg["nc"], density=not cfg["no_density"], anisotropic=not cfg["isotropic"], stencil=cfg.get("stencil", 1), quad=cfg.get("quad", 1), cgrid=cfg.get("cgrid", 0)).to(dev)
    m.load_state_dict(torch.load(f"runs/{r}/best.pt", map_location=dev)); models[r] = m.eval()
table, dump = {}, {}
for suite in a.suites:
    ds = D.part(suite, a.split); per = int(ds.meta[0]["per"]); ds.items = ds.items[::per]            # one load per medium
    nf = int(ds.meta[0]["nf"]); L = int(ds.meta[0].get("domain", 1)); nc = a.nc * L; r = nf // nc
    acc, t0 = {}, time.time()
    with torch.no_grad():
        for b in torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False):
            s = b["s"].to(dev); f = S.lowpass(b["force"].to(dev), nc).to(DT)
            if f.abs().max() == 0:                                           # suites without a force (initial-value problems): a smooth random one
                f = S.lowpass(torch.randn(s.shape[0], 2, 8, 8, device=dev, dtype=DT), 8); f = S.upsample(f - f.mean(dim=(-2, -1), keepdim=True), nc)
            lam, mu = S.lame(torch.exp(s.to(DT)))
            u_ref, C_ref = solve((lam, mu), S.upsample(f, nf), nf); u_ref = S.lowpass(u_ref, nc); e_ref = S.grad(u_ref)
            cand = {k: m(s)[0] for k, m in models.items()}; cand.update({k: K.RULES[k](s, r) for k in a.rules})
            for k, C in cand.items():
                u, Ce = solve(to64(C), f, nc)
                rel = lambda x, y: ((x - y).flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1)).cpu()
                acc.setdefault(k, []).append(torch.stack([rel(u, u_ref), rel(S.grad(u), e_ref), rel(Ce, C_ref)], 1))
                key = os.path.basename(suite) + "/" + k
                dump.setdefault(key + "/Ceff", []).append(Ce.cpu()); dump.setdefault(key + "/strain", []).append(S.grad(u).float().cpu()) if len(dump.get(key + "/strain", [])) < 1 else None
            key = os.path.basename(suite) + "/fine"; dump.setdefault(key + "/Ceff", []).append(C_ref.cpu()); dump.setdefault(os.path.basename(suite) + "/kappa", []).append(b["kappa"].float())
            if len(dump.get(key + "/strain", [])) < 1:
                dump.setdefault(key + "/strain", []).append(e_ref.float().cpu()); dump.setdefault(key + "/medium", []).append(torch.nn.functional.avg_pool2d(b["s"], 4).float())
            print(f"  {sum(len(q) for q in acc[next(iter(acc))])}/{len(ds)} media, {time.time() - t0:.0f}s", flush=True)
    res = {k: torch.cat(v) for k, v in acc.items()}
    table[suite] = {k: v.mean(0).tolist() for k, v in res.items()}
    for k, v in res.items():
        dump[os.path.basename(suite) + "/" + k + "/errors"] = [v]
    print(f"{suite}: {len(ds)} media, coarse grid {nc}^2, {time.time() - t0:.0f}s   relative error of displacement / strain / effective stiffness", flush=True)
    for k, v in res.items():
        print(f"    {k:42s} {v[:, 0].mean():.4f} / {v[:, 1].mean():.4f} / {v[:, 2].mean():.5f}", flush=True)
if a.out:
    json.dump(table, open(a.out, "w"), indent=1)
if a.dump:
    import numpy as np
    np.savez_compressed(a.dump, **{k: torch.cat(v).numpy() for k, v in dump.items()})
