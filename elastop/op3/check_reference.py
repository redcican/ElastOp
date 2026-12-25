"""Accuracy of the 3D reference: the same continuous medium and load solved on 128^3 and on 192^3, compared on the
32^3 grid with the error measure of the paper.  Hard case (contrast 20, smallest features, sharpest interface)
and a typical case."""
import math, sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from op3 import spectral as S
dev = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"; torch.manual_seed(3); NS, T, t_total = 32, 20, 2.56
strain = lambda q: torch.stack([S.grad(q[:, i, 3:]) for i in range(q.shape[1])], 1)
rms = lambda q: q.flatten(2).norm(dim=2).pow(2).mean(dim=1, keepdim=True).sqrt()
for kappa, ell, width in ((20.0, 3.0, 1.5), (6.0, 5.0, 2.0)):
    n0 = 128; k = 2 * math.pi * torch.fft.fftfreq(n0, d=1.0, device=dev)
    k2 = k.view(-1, 1, 1) ** 2 + k.view(1, -1, 1) ** 2 + k.view(1, 1, -1) ** 2
    g = torch.fft.ifftn(torch.fft.fftn(torch.randn(1, n0, n0, n0, device=dev), dim=S.D3) * torch.exp(-0.25 * k2 * ell ** 2), dim=S.D3).real; g = g / g.std()
    thr = torch.quantile(g.flatten()[::7], 0.65)
    kk = torch.fft.fftfreq(NS, d=1.0 / NS, device=dev); mask = (kk.view(-1, 1, 1) ** 2 + kk.view(1, -1, 1) ** 2 + kk.view(1, 1, -1) ** 2) <= 9
    force = torch.fft.ifftn(torch.fft.fftn(torch.randn(1, 3, NS, NS, NS, device=dev), dim=S.D3) * mask, dim=S.D3).real
    force = force - force.mean(dim=S.D3, keepdim=True); force = force / force.std(); f0 = torch.tensor([2.0], device=dev)
    out = {}
    for nf in (128, 192):
        med = torch.tanh((S.upsample(g, nf) - thr) * ell / width).unsqueeze(1)
        lam, mu = S.lame(kappa ** (0.5 * med)); cmax = (lam + 2 * mu).amax().sqrt().item() * 0.3 / 0.25
        z = torch.zeros(1, 3, nf, nf, nf, device=dev); t0 = time.time()
        with torch.no_grad():
            out[nf] = S.rollout(z, z, (lam, mu), T, t_total / T, cmax, force=S.upsample(force, nf), f0=f0, keep=lambda q: S.lowpass(q, NS))
        print(f"  {nf}^3: {time.time() - t0:.0f}s", flush=True)
    r = out[192]; y = out[128]
    e = 0.5 * ((y[:, :, :3] - r[:, :, :3]).flatten(2).norm(dim=2) / rms(r[:, :, :3]) + (strain(y) - strain(r)).flatten(2).norm(dim=2) / rms(strain(r)))
    print(f"contrast {kappa}, feature size {ell}, interface {width}: 128^3 against 192^3, mean over frames {e.mean().item():.5f}, last frame {e[0, -1].item():.5f}", flush=True)
