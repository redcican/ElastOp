"""ElastOp in one file: predict a coarse operator for a new medium and compare with classical coefficient rules.

A random two-phase medium is generated on 512^2 voxels, the fine reference is computed with the pseudo-spectral
solver, and three coarse models with 64^2 unknowns are run with the same solver and the same time-step rule:
the learned operator, the stiffness sampled at the nodes, and the filtered log-stiffness.  The error is the measure
of the paper (velocity and strain against the filtered fine solution, mean over the frames).

    python examples/quickstart.py --device cuda:0                     # weights from the Hugging Face Hub
    python examples/quickstart.py --weights hf_export/2d-n64-p2       # weights from a local folder

The fine reference dominates the run time (about 10^4 time steps on 512^2 nodes): a minute on a GPU, much longer
on a CPU; --nf 256 gives a faster, less resolved reference for a first try on a CPU.
"""
import argparse, math, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "elastop"))
from op import spectral as S, classical as K
from op.model import tight_speed
import weights as W

p = argparse.ArgumentParser()
p.add_argument("--weights", default="2d-n64-p2", help="name of a released model or a local folder"); p.add_argument("--repo", default="")
p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu"); p.add_argument("--seed", type=int, default=0)
p.add_argument("--kappa", type=float, default=10.0, help="stiffness contrast"); p.add_argument("--ell", type=float, default=10.0, help="correlation length in fine voxels (of a 512^2 map)")
p.add_argument("--f0", type=float, default=1.5, help="peak frequency of the Ricker wavelet"); p.add_argument("--kmax", type=int, default=3, help="largest wavenumber of the force pattern")
p.add_argument("--frames", type=int, default=25); p.add_argument("--t_total", type=float, default=3.2); p.add_argument("--nf", type=int, default=512)
a = p.parse_args()
dev = a.device; gen = torch.Generator(device=dev).manual_seed(a.seed)
model, cfg = W.load(a.weights, a.repo or None, dev)
assert cfg["dim"] == 2, "this example is two-dimensional"
nc, nf = cfg["solution_grid"], a.nf; r = cfg["fine_grid"] // nc
assert nf % nc == 0 and nf // nc >= r // 2

# ---- medium: thresholded Gaussian random field with a smooth interface; log Young's modulus s = (log kappa / 2) * m, m in (-1, 1)
k = 2.0 * math.pi * torch.fft.fftfreq(nf, d=1.0, device=dev); k2 = k.view(-1, 1) ** 2 + k.view(1, -1) ** 2; ell = a.ell * nf / 512
g = torch.fft.ifft2(torch.fft.fft2(torch.randn(nf, nf, device=dev, generator=gen)) * torch.exp(-0.25 * k2 * ell ** 2)).real; g = g / g.std()
m = torch.tanh((g - torch.quantile(g.flatten()[::5], 0.65)) * ell / (4.0 * nf / 512))
s = (0.5 * math.log(a.kappa) * m).view(1, 1, nf, nf)

# ---- load: band-limited force pattern, Ricker wavelet in time
kk = torch.fft.fftfreq(nc, d=1.0 / nc, device=dev); mask = (kk.view(-1, 1) ** 2 + kk.view(1, -1) ** 2) <= a.kmax ** 2
q = torch.fft.ifft2(torch.fft.fft2(torch.randn(1, 2, nc, nc, device=dev, generator=gen)) * mask).real
q = q - q.mean(dim=(-2, -1), keepdim=True); q = q / q.std(); f0 = torch.tensor([a.f0], device=dev)
dtf = a.t_total / a.frames

with torch.no_grad():
    # ---- fine reference, stored after a low-pass filter to the solution grid
    lam, mu = S.lame(torch.exp(s)); cmax = (lam + 2 * mu).amax().sqrt().item(); t0 = time.time()
    z = torch.zeros(1, 2, nf, nf, device=dev)
    ref = S.rollout(z, z, (lam, mu), 1.0, a.frames, dtf, cmax, force=S.upsample(q, nf), f0=f0, keep=lambda y: S.lowpass(y, nc))
    print(f"fine reference: {nf}^2 nodes, {a.frames * S.steps_per_frame(nf, cmax, dtf)} time steps, {time.time() - t0:.0f} s")

    # ---- coarse models: one solver, one time-step rule (60 % of the stability limit of each operator)
    s_net = s if nf == cfg["fine_grid"] else S.upsample(s, cfg["fine_grid"])       # the network reads a map with 8 voxels per coarse cell
    one = torch.ones(1, 1, nc, nc, device=dev); zc = torch.zeros(1, 2, nc, nc, device=dev)
    cand = {"learned operator (ElastOp)": model(s_net), "stiffness sampled at the nodes": (K.RULES["point-sampled"](s, nf // nc), one),
            "filtered log-stiffness": (K.RULES["low-pass log"](s, nf // nc), one)}
    strain = lambda y: torch.stack([S.grad(y[:, i, 2:]) for i in range(y.shape[1])], 1)
    rms = lambda y: y.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
    sv, se = rms(ref[:, :, :2]), rms(strain(ref))
    print(f"\ncontrast {a.kappa:g}, correlation length {a.ell:g} voxels = {a.ell / r:.2f} coarse cells, {nc}^2 unknowns")
    for name, (C, ri) in cand.items():
        c = tight_speed(C, ri, nc); t0 = time.time()
        y = (S.rollout_fast if ri is None else S.rollout)(zc, zc, C, ri, a.frames, dtf, c, force=q, f0=f0)
        e = 0.5 * ((y[:, :, :2] - ref[:, :, :2]).flatten(2).norm(dim=2) / sv + (strain(y) - strain(ref)).flatten(2).norm(dim=2) / se)
        print(f"  {name:32s} error {100 * e.mean().item():6.2f} %   last frame {100 * e[0, -1].item():6.2f} %   ({a.frames * S.steps_per_frame(nc, c, dtf)} time steps, {time.time() - t0:.1f} s)")
