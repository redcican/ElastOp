"""What the network predicts, read against closed-form rules on the same coefficient grid.

(A) Closed-form rules placed on the coefficient grid of the model (2N for N unknowns) and used in the same operator
    form (strain interpolated, product low-passed): point sampling, Gaussian-window Voigt / Reuss / geometric means
    and the laminate (Backus) rule, whose stiffness across the local interface is the harmonic mean and along it the
    arithmetic mean.  Their wave errors on the test split say how much of the gain is the operator form with a rule
    and how much is learned.
(B) Per-node distance of the predicted stiffness from each rule, at interface and at bulk nodes, and the angle between
    the stiff principal direction of the predicted stiffness and the interface tangent.

Mandel order (xx, yy, sqrt2 xy); x is the first spatial axis, y the second (as in op/spectral.py)."""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op import spectral as S, data as D
from op.model import CoeffNet, tight_speed

p = argparse.ArgumentParser()
p.add_argument("--run", default="Q64"); p.add_argument("--data", nargs="+", default=D.CORPUS); p.add_argument("--split", default="test"); p.add_argument("--device", default="cpu")
p.add_argument("--stride", type=int, default=1); p.add_argument("--batch", type=int, default=4); p.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0], help="standard deviation of the averaging window, fine voxels")
p.add_argument("--no_waves", action="store_true"); p.add_argument("--dump", default="", help="npz for the figure: directional stiffness ratios at interface nodes (subsampled) and the predicted stiffness of one medium (--dump_item)"); p.add_argument("--dump_item", type=int, default=0); p.add_argument("--out", default="")
a = p.parse_args()
dev = a.device
cfg = json.load(open(f"runs/{a.run}/log.json"))["args"]
model = CoeffNet(factor=cfg["nf"] // cfg["nc"], density=not cfg["no_density"], anisotropic=not cfg["isotropic"], stencil=cfg.get("stencil", 1), quad=cfg.get("quad", 1), cgrid=cfg.get("cgrid", 0)).to(dev)
model.load_state_dict(torch.load(f"runs/{a.run}/best.pt", map_location=dev)); model.eval()
ds = D.SourceSet(a.data, a.split); ds.items = ds.items[::a.stride]
nc = cfg["nc"]; T = ds.F[0].shape[1] - 1; dtf = ds.t_total / T
SQ2 = math.sqrt(2.0)


def gauss(q, sigma):
    """periodic Gaussian average, standard deviation `sigma` voxels; q [B,c,n,n]"""
    n = q.shape[-1]; k = 2.0 * math.pi * torch.fft.fftfreq(n, device=q.device, dtype=q.dtype)
    g = torch.exp(-0.5 * sigma ** 2 * (k.view(-1, 1) ** 2 + k.view(1, -1) ** 2))
    return torch.fft.ifft2(torch.fft.fft2(q) * g).real


def normal_angle(s, sigma, r):
    """angle of the gradient of the smoothed log stiffness (interface normal) at the coefficient nodes, and its size"""
    g = gauss(s, sigma)
    gx = 0.5 * (torch.roll(g, -1, -2) - torch.roll(g, 1, -2)); gy = 0.5 * (torch.roll(g, -1, -1) - torch.roll(g, 1, -1))
    return torch.atan2(gy, gx)[..., ::r, ::r], (gx ** 2 + gy ** 2).sqrt()[..., ::r, ::r]


def rot(theta):
    """Mandel rotation [B,n,n,3,3]: components in the (normal, tangent) frame -> (x, y) frame"""
    c, s_ = torch.cos(theta)[:, 0], torch.sin(theta)[:, 0]
    return torch.stack([torch.stack([c * c, s_ * s_, -SQ2 * c * s_], -1), torch.stack([s_ * s_, c * c, SQ2 * c * s_], -1), torch.stack([SQ2 * c * s_, -SQ2 * c * s_, c * c - s_ * s_], -1)], -2)


def laminate(s, r, sigma):
    """Backus average over a Gaussian window with the local interface normal; [B,3,3,m,m]"""
    lam, mu = S.lame(torch.exp(s)); M = lam + 2 * mu
    av = lambda q: gauss(q, sigma)[..., ::r, ::r]
    HM = 1.0 / av(1.0 / M); G = 1.0 / av(1.0 / (2 * mu)); al = av(lam / M)
    Cnn, Cnt, Ctt = HM, HM * al, av(M - lam ** 2 / M) + al ** 2 * HM
    z = torch.zeros_like(HM)
    Cl = torch.stack([torch.cat([Cnn, Cnt, z], 1), torch.cat([Cnt, Ctt, z], 1), torch.cat([z, z, G], 1)], 1).permute(0, 3, 4, 1, 2)      # (nn, tt, sqrt2 nt)
    R = rot(normal_angle(s, max(sigma, 2.0), r)[0])
    return (R @ Cl @ R.transpose(-1, -2)).permute(0, 3, 4, 1, 2)


def rules(s, r):
    fine = lambda q: S.iso(*S.lame(torch.exp(q)))
    out = {"point-sampled": fine(s[..., ::r, ::r]), "low-pass log": fine(S.lowpass(s, s.shape[-1] // r))}
    inv = lambda C: torch.linalg.inv(C.permute(0, 3, 4, 1, 2)).permute(0, 3, 4, 1, 2)
    for sg in a.sigmas:
        Cf = fine(s).flatten(1, 2)
        out[f"Voigt, window {sg:g}"] = gauss(Cf, sg)[..., ::r, ::r].unflatten(1, (3, 3))
        out[f"Reuss, window {sg:g}"] = inv(gauss(inv(fine(s)).flatten(1, 2), sg)[..., ::r, ::r].unflatten(1, (3, 3)))
        out[f"geometric, window {sg:g}"] = fine(gauss(s, sg)[..., ::r, ::r])
        out[f"laminate, window {sg:g}"] = laminate(s, r, sg)
    return out


strain = lambda q: torch.stack([S.grad(q[:, i, 2:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
fro = lambda C: C.flatten(1, 2).norm(dim=1)
acc, dist, ang, ratio, t0 = {}, {}, [], [], time.time()
with torch.no_grad():
    for ib, b in enumerate(torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=2)):
        s = b["s"].to(dev); Cp = model(s)[0].C; pn = Cp.shape[-1]; r = s.shape[-1] // pn
        cand = rules(s, r)
        # (B) distances per node; interface nodes: Voigt and Reuss means over the window 2 differ by more than 2 %
        gap = fro(cand["Voigt, window 2"] - cand["Reuss, window 2"]) / fro(cand["Voigt, window 2"]); face = gap > 0.02
        for k, C in cand.items():
            d = fro(Cp - C) / fro(Cp)
            dist.setdefault(k, [[], []]); dist[k][0].append(d[face].cpu()); dist[k][1].append(d[~face].cpu())
        ev, vec = torch.linalg.eigh(Cp.permute(0, 2, 3, 1, 0 + 1) if False else Cp.permute(0, 3, 4, 1, 2))
        # directional stiffness along and across the interface: e^T C e for the uniaxial strain along the tangent / the normal
        th = normal_angle(s, 2.0, r)[0][:, 0]; c, s_ = torch.cos(th), torch.sin(th)
        en = torch.stack([c * c, s_ * s_, SQ2 * c * s_], -1); et = torch.stack([s_ * s_, c * c, -SQ2 * c * s_], -1)
        q = lambda C, e: torch.einsum("bxyi,bijxy,bxyj->bxy", e, C, e)
        P0 = cand["point-sampled"]
        Lm = cand["laminate, window 2"]
        ratio.append(torch.stack([(q(Cp, et) / q(P0, et))[face], (q(Cp, en) / q(P0, en))[face], (q(Cp, et) / q(Cp, en))[face], (q(Lm, et) / q(Lm, en))[face], (q(Lm, et) / q(P0, et))[face], (q(Lm, en) / q(P0, en))[face]], 1).cpu())
        if a.dump and ib * a.batch <= a.dump_item < (ib + 1) * a.batch:
            j = a.dump_item - ib * a.batch
            one = {"s": s[j, 0].cpu().numpy(), "C": Cp[j].cpu().numpy(), "C0": P0[j].cpu().numpy(), "face": face[j].cpu().numpy(), "theta": th[j].cpu().numpy(), "kappa": float(b["kappa"][j])}
        if not a.no_waves:
            ref = S.lowpass(b["fields"].to(dev), nc); force = S.lowpass(b["force"].to(dev), nc); f0 = b["f0"].to(dev); z = torch.zeros_like(force)
            sc = (rms(ref[:, 1:, :2]), rms(strain(ref[:, 1:])))
            for k, C in {a.run: Cp, **cand}.items():
                Q = S.QuadOp(C)
                y = S.rollout_fast(z, z, Q, None, T, dtf, tight_speed(Q, None, nc), force=force, f0=f0)
                acc.setdefault(k, []).append((0.5 * ((y[:, :, :2] - ref[:, 1:, :2]).flatten(2).norm(dim=2) / sc[0] + (strain(y) - strain(ref[:, 1:])).flatten(2).norm(dim=2) / sc[1])).cpu())
        if ib % 5 == 0:
            print(f"  {(ib + 1) * a.batch}/{len(ds)}  {time.time() - t0:.0f}s", flush=True)
out = {"waves": {}, "distance": {}}
if acc:
    print(f"\nrules on the coefficient grid ({pn}^2) in the operator form of the model, {len(ds)} trajectories [{a.split}]: mean over frames (final frame)")
    for k, v in acc.items():
        v = torch.cat(v); out["waves"][k] = {"mean": v.mean().item(), "final": v[:, -1].mean().item()}
        print(f"    {k:26s} {v.mean():.4f} ({v[:, -1].mean():.4f})")
print("\nrelative distance of the predicted stiffness from each rule: interface nodes, bulk nodes (mean; median)")
for k, (f, o) in dist.items():
    f, o = torch.cat(f), torch.cat(o); out["distance"][k] = {"interface_mean": f.mean().item(), "interface_median": f.median().item(), "bulk_mean": o.mean().item(), "bulk_median": o.median().item()}
    print(f"    {k:26s} {f.mean():.4f} {o.mean():.4f}   ({f.median():.4f} {o.median():.4f})")
R_ = torch.cat(ratio); out["interface_fraction"] = len(R_) / (len(ds) * pn * pn)
out["directional"] = {"along / point": R_[:, 0].mean().item(), "across / point": R_[:, 1].mean().item(), "along / across, predicted": R_[:, 2].mean().item(), "along / across, laminate window 2": R_[:, 3].mean().item()}
print(f"\ninterface nodes: {100 * out['interface_fraction']:.1f} % of all; uniaxial stiffness of the predicted matrix, mean over interface nodes: along the interface / point-sampled {R_[:, 0].mean():.3f}, "
      f"across / point-sampled {R_[:, 1].mean():.3f}, along / across {R_[:, 2].mean():.3f} (laminate rule, window 2: {R_[:, 3].mean():.3f})")
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
if a.dump:
    import numpy as np
    np.savez_compressed(a.dump, ratios=R_[::5].numpy(), columns=np.array(["along/point ours", "across/point ours", "along/across ours", "along/across laminate", "along/point laminate", "across/point laminate"]), **{"one_" + k: v for k, v in one.items()})
