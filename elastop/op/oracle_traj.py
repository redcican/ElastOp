"""Which form of coarse model can approach the static-condensation operator when it is trained through the solver?

For a few unseen media, the coefficients of a coarse model are fitted directly (no network) by multiple shooting on
reference trajectories of several loads generated here, then tested on the two loads of the corpus (not used in the
fit).  This separates the limit of the model form from the limit of a network that has to predict it.

Forms (all symmetric positive semi-definite by construction, all starting at the point-sampled model):
    node          one stiffness matrix per node, C = L exp(S) L^T
    stencil k m   sigma = A^T A eps over a k x k stencil with m internal strain channels (op/spectral.py::StencilOp)
    grad m        sigma = A^T A eps with A eps = A0 eps + A1 d_x eps + A2 d_y eps (strain-gradient form, GradOp)
Optionally an inverse density per node (--density).
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D
from op.model import wave_speed, IDX

p = argparse.ArgumentParser()
p.add_argument("--data", nargs="+", required=True); p.add_argument("--device", default="cuda:1"); p.add_argument("--nc", type=int, default=64); p.add_argument("--nf", type=int, default=512)
p.add_argument("--count", type=int, default=4); p.add_argument("--stride", type=int, default=26); p.add_argument("--n_src", type=int, default=16)
p.add_argument("--forms", nargs="+", default=["node", "stencil-3-3", "grad-3", "stencil-3-6"]); p.add_argument("--steps", type=int, default=1000); p.add_argument("--window", type=int, default=2)
p.add_argument("--per_step", type=int, default=4); p.add_argument("--lr", type=float, default=3e-3); p.add_argument("--density", action="store_true"); p.add_argument("--cache", default="runs/oracle_traj_ref.pt")
p.add_argument("--out", default="")
a = p.parse_args()
dev, r, NS = a.device, a.nf // a.nc, 128
ds = D.SourceSet(a.data, "val"); ds.items = ds.items[::a.stride][:a.count]
T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
b = next(iter(torch.utils.data.DataLoader(ds, batch_size=a.count, shuffle=False)))
s = b["s"].to(dev); M = s.shape[0]
strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
err = lambda y, ref, sc: 0.5 * ((y[:, :, :2] - ref[:, :, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref)).flatten(2).norm(dim=2) / sc[1])
scales = lambda ref: (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
# test loads: those of the corpus
ref_t = S.lowpass(b["fields"].to(dev), a.nc); force_t = S.lowpass(b["force"].to(dev), a.nc); f0_t = b["f0"].to(dev); sc_t = scales(ref_t)
# training loads: generated here with the reference solver (same recipe as the corpus)
if os.path.exists(a.cache):
    ref, force, f0 = [q.to(dev) for q in torch.load(a.cache)]
else:
    gen = torch.Generator(device=dev).manual_seed(7); t0 = time.time(); ref, force, f0 = [], [], []
    k = torch.fft.fftfreq(NS, d=1.0 / NS, device=dev); kk2 = k.view(-1, 1) ** 2 + k.view(1, -1) ** 2
    with torch.no_grad():
        for m in range(M):
            n = a.n_src; kmax = torch.randint(1, 5, (n,), device=dev, generator=gen).float()
            g = torch.fft.ifft2(torch.fft.fft2(torch.randn(n, 2, NS, NS, device=dev, generator=gen)) * (kk2.unsqueeze(0) <= kmax.view(-1, 1, 1) ** 2).unsqueeze(1)).real
            g = g - g.mean(dim=(-2, -1), keepdim=True); g = g / g.flatten(1).std(dim=1).view(-1, 1, 1, 1)
            fr = 1.0 + torch.rand(n, device=dev, generator=gen)
            lam, mu = S.lame(torch.exp(s[m:m + 1])); z = torch.zeros(n, 2, a.nf, a.nf, device=dev)
            y = S.rollout(z, z, (lam, mu), 1.0, T, dtf, (lam + 2 * mu).amax().sqrt().item(), force=S.upsample(g, a.nf), f0=fr, keep=lambda q: S.lowpass(q, a.nc))
            ref.append(torch.cat([torch.zeros_like(y[:, :1]), y], 1)); force.append(S.lowpass(g, a.nc)); f0.append(fr)
    ref, force, f0 = torch.stack(ref), torch.stack(force), torch.stack(f0)                      # [M, n_src, ...]
    torch.save((ref.cpu(), force.cpu(), f0.cpu()), a.cache); print(f"reference trajectories for {M} media x {a.n_src} loads: {time.time() - t0:.0f}s", flush=True)
sc = scales(ref.flatten(0, 1)); sc = (sc[0].view(M, a.n_src, 1), sc[1].view(M, a.n_src, 1))
lam, mu = S.lame(torch.exp(s[..., ::r, ::r])); C0 = S.iso(lam, mu)
Lt = torch.linalg.cholesky(C0.permute(0, 3, 4, 1, 2)).transpose(-1, -2)                         # [M,n,n,3,3]
one = torch.ones(M, 1, a.nc, a.nc, device=dev); z = torch.zeros_like(force_t)
res = {"point-sampled": err(S.rollout(z, z, C0, one, T, dtf, wave_speed(C0, one), force=force_t, f0=f0_t), ref_t[:, 1:], sc_t).mean(1).tolist()}
print("contrast:                 " + " ".join(f"{float(q):6.1f}" for q in b["kappa"]))
print("point-sampled:            " + " ".join(f"{q:.4f}" for q in res["point-sampled"]), flush=True)


def build(form, P, rep=1):
    """parameters -> (stiffness operator, inverse density) for the M media, each repeated `rep` times"""
    ri = torch.exp(P["d"]).repeat_interleave(rep, 0) if a.density else one.repeat_interleave(rep, 0)
    Sm = torch.zeros(M, a.nc, a.nc, 3, 3, device=dev)
    for c, (i, j) in enumerate(IDX):
        Sm[..., i, j] = Sm[..., j, i] = P["S"][:, c]
    if form == "node":
        C = (Lt.transpose(-1, -2) @ torch.linalg.matrix_exp(Sm) @ Lt).permute(0, 3, 4, 1, 2)
        return C.repeat_interleave(rep, 0), ri
    if form.startswith("green"):                                                               # per-node stiffness + B^T Gamma0 B, B in units of the local Cholesky factor
        A = (Lt.transpose(-1, -2) @ torch.linalg.matrix_exp(Sm) @ Lt).permute(0, 3, 4, 1, 2)
        Bm = (P["B"].permute(0, 2, 3, 1).unflatten(-1, (3, 3)) @ Lt).permute(0, 3, 4, 1, 2)
        return S.GreenOp(A.repeat_interleave(rep, 0), Bm.repeat_interleave(rep, 0)), ri
    if form.startswith("quad"):                                                                # one matrix per node of a p-times finer grid
        q = int(form.split("-")[1]); Sq = torch.zeros(M, a.nc * q, a.nc * q, 3, 3, device=dev)
        for c, (i, j) in enumerate(IDX):
            Sq[..., i, j] = Sq[..., j, i] = P["Sq"][:, c]
        lq, mq = S.lame(torch.exp(s[..., ::r // q, ::r // q])); Lq = torch.linalg.cholesky(S.iso(lq, mq).permute(0, 3, 4, 1, 2))
        if form.startswith("quadst"):                                                          # 3x3 stencil operator on the finer grid
            k = int(form.split("-")[2]); Wq = P["Wq"].clone(); Wq[..., k * k // 2, :, :] = Wq[..., k * k // 2, :, :] + torch.linalg.matrix_exp(0.5 * Sq)
            A = (Wq @ Lq.transpose(-1, -2).unsqueeze(-3)).permute(0, 4, 5, 3, 1, 2).repeat_interleave(rep, 0)
            return S.QuadOp(S.StencilOp(A, k)), ri
        Cq = (Lq @ torch.linalg.matrix_exp(Sq) @ Lq.transpose(-1, -2)).permute(0, 3, 4, 1, 2).repeat_interleave(rep, 0)
        return (S.RelaxOp(Cq, int(form.split("-")[2])) if form.startswith("quadrelax") else S.QuadOp(Cq)), ri
    W = P["W"].clone()                                                                         # [M,n,n,K,m,3] dimensionless factors, A_d = W_d L^T
    kind, c0 = form.split("-")[0], (int(form.split("-")[1]) ** 2 // 2 if form.startswith("stencil") else 0)
    W[..., c0, :3, :] = W[..., c0, :3, :] + torch.linalg.matrix_exp(0.5 * Sm)
    A = (W @ Lt.unsqueeze(-3)).permute(0, 4, 5, 3, 1, 2).repeat_interleave(rep, 0)              # [M rep, m, 3, K, n, n]
    return (S.StencilOp(A, int(form.split("-")[1])) if kind == "stencil" else S.GradOp(A)), ri


for form in a.forms:
    t0 = time.time(); torch.manual_seed(0)
    P = {"S": torch.zeros(M, 6, a.nc, a.nc, device=dev, requires_grad=True)}
    if a.density:
        P["d"] = torch.zeros(M, 1, a.nc, a.nc, device=dev, requires_grad=True)
    if form.startswith("green"):
        if form.startswith("greenp"):                                                          # physical start: B = scale * (C - C0), the polarisation stiffness against the reference medium
            l0, m0 = S.lame(torch.ones(M, 1, a.nc, a.nc, device=dev)); dC = (C0 - S.iso(l0, m0)).permute(0, 3, 4, 1, 2)
            P["B"] = (float(form.split("-")[1]) * dC @ torch.linalg.inv(Lt)).flatten(-2).permute(0, 3, 1, 2).clone().requires_grad_(True)
        else:
            P["B"] = (float(form.split("-")[1]) * torch.randn(M, 9, a.nc, a.nc, device=dev)).requires_grad_(True)
    elif form.startswith("quad"):
        q = int(form.split("-")[1]); P["Sq"] = torch.zeros(M, 6, a.nc * q, a.nc * q, device=dev, requires_grad=True)
        if form.startswith("quadst"):
            k = int(form.split("-")[2]); P["Wq"] = torch.zeros(M, a.nc * q, a.nc * q, k * k, 3, 3, device=dev, requires_grad=True)
    elif form != "node":
        parts = form.split("-"); K, m = (int(parts[1]) ** 2, int(parts[2])) if parts[0] == "stencil" else (3, int(parts[1]))
        W = torch.zeros(M, a.nc, a.nc, K, m, 3, device=dev)
        if m > 3:
            W[..., 3:, :] = 0.02 * torch.randn(M, a.nc, a.nc, K, m - 3, 3, device=dev)
        if parts[0] == "grad":                                                                 # derivative factors carry a length: start small, in units of the coarse cell
            W = W / 1.0
        P["W"] = W.requires_grad_(True)
    gscale = 1.0 / (2 * math.pi * a.nc) if form.startswith("grad") else 1.0
    if form.startswith("grad"):                                                                # express the gradient factors in units of the coarse cell
        raw = P["W"]; unit = torch.tensor([1.0, gscale, gscale], device=dev).view(1, 1, 1, 3, 1, 1)
        get = lambda: {**P, "W": raw * unit}
    else:
        get = lambda: P
    opt = torch.optim.Adam(list(P.values()), lr=a.lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for it in range(a.steps):
        j = torch.randint(0, a.n_src, (a.per_step,), device=dev); i0 = int(torch.randint(0, T - a.window + 1, (1,)))
        C, ri = build(form, get(), a.per_step)
        rf, fo, fq = ref[:, j].flatten(0, 1), force[:, j].flatten(0, 1), f0[:, j].flatten()
        y = S.rollout(rf[:, i0, 2:], rf[:, i0, :2], C, ri, a.window, dtf, wave_speed(C, ri), force=fo, f0=fq, t0=i0 * dtf)
        loss = err(y, rf[:, i0 + 1:i0 + 1 + a.window], (sc[0][:, j].flatten(0, 1), sc[1][:, j].flatten(0, 1))).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if it % 250 == 0:
            print(f"    {form} step {it}: window loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    with torch.no_grad():
        C, ri = build(form, get())
        e_test = err(S.rollout(z, z, C, ri, T, dtf, wave_speed(C, ri), force=force_t, f0=f0_t), ref_t[:, 1:], sc_t).mean(1)
        C, ri = build(form, get(), 4); zz = torch.zeros(4 * M, 2, a.nc, a.nc, device=dev); rf = ref[:, :4].flatten(0, 1)
        e_fit = err(S.rollout(zz, zz, C, ri, T, dtf, wave_speed(C, ri), force=force[:, :4].flatten(0, 1), f0=f0[:, :4].flatten()), rf[:, 1:], (sc[0][:, :4].flatten(0, 1), sc[1][:, :4].flatten(0, 1))).mean(1).view(M, 4).mean(1)
    res[form] = e_test.tolist(); res[form + " (fitted loads)"] = e_fit.tolist()
    print(f"{form:14s} new loads: " + " ".join(f"{q:.4f}" for q in e_test.tolist()) + "   fitted loads: " + " ".join(f"{q:.4f}" for q in e_fit.tolist()) + f"   ({time.time() - t0:.0f}s)", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"))
