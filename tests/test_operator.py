"""Structural properties of the predicted operator, with random weights on small grids (CPU, a few seconds):
symmetric positive definite nodal stiffness, symmetric positive semi-definite operator, start of the training at
the classical model, and conservation of the discrete energy by the solver."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "elastop"))
from op import spectral as S
from op.model import CoeffNet, tight_speed
from op3 import spectral as S3
from op3.model import CoeffNet3

torch.manual_seed(0)
NF, NC = 64, 8                                                    # 8 voxels per coarse cell, as in the paper


def medium(kappa=20.0):
    g = torch.randn(1, 1, NF, NF); k = torch.fft.fftfreq(NF) * 2 * torch.pi
    g = torch.fft.ifft2(torch.fft.fft2(g) * torch.exp(-4.0 * (k.view(-1, 1) ** 2 + k.view(1, -1) ** 2))).real
    return 0.5 * torch.log(torch.tensor(kappa)) * torch.tanh(3 * g / g.std())


def coarse_field():
    """random field of the coarse space: the modes |m_i| < N / 2, i.e. without the Nyquist modes, which the solver never carries"""
    W = torch.fft.fft2(torch.randn(1, 2, NC, NC, dtype=torch.float64)); W[..., NC // 2, :] = 0; W[..., :, NC // 2] = 0
    return torch.fft.ifft2(W).real


def net(p=2, random_head=True):
    m = CoeffNet(factor=NF // NC, density=False, quad=p).double()
    if random_head:
        torch.nn.init.normal_(m.head.weight, std=0.3)
    return m.eval()


def test_training_starts_from_nodal_sampling():
    s = medium().double(); C, _ = net(random_head=False)(s)
    C0 = S.iso(*S.lame(torch.exp(s[..., ::NF // (2 * NC), ::NF // (2 * NC)])))
    assert torch.allclose(C.C, C0, rtol=1e-10, atol=1e-12)


def test_nodal_stiffness_is_symmetric_positive_definite():
    s = medium().double(); C, _ = net()(s); M = C.C.permute(0, 3, 4, 1, 2)
    assert M.shape[-3] == 2 * NC and torch.allclose(M, M.transpose(-1, -2))
    assert torch.linalg.eigvalsh(M).min() > 0


def test_operator_is_symmetric_positive_semidefinite():
    s = medium().double(); C, _ = net()(s); K = lambda w: -S.div(S.stress(S.grad(w), C))
    x, y = coarse_field(), coarse_field()
    a, b = (y * K(x)).sum(), (x * K(y)).sum()
    assert abs(a - b) <= 1e-10 * abs(a)
    assert (x * K(x)).sum() >= 0


def test_operator_is_symmetric_for_any_grid_field():
    """also for fields with Nyquist modes, which interpolation and filter both exclude"""
    s = medium().double(); C, _ = net()(s); K = lambda w: -S.div(S.stress(S.grad(w), C))
    x, y = torch.randn(1, 2, NC, NC, dtype=torch.float64), torch.randn(1, 2, NC, NC, dtype=torch.float64)
    a, b = (y * K(x)).sum(), (x * K(y)).sum()
    assert abs(a - b) <= 1e-10 * abs(a)
    assert (x * K(x)).sum() >= 0


def test_energy_is_conserved_without_load():
    s = medium().double(); C, _ = net()(s)
    v0 = S.upsample(S.lowpass(torch.randn(1, 2, NC, NC, dtype=torch.float64), 4), NC); u0 = torch.zeros_like(v0)
    y = S.rollout_fast(u0, v0, C, None, 40, 0.05, tight_speed(C, None, NC))
    def energy(q):
        v, e = q[:, :2], S.grad(q[:, 2:])
        return 0.5 * (v * v).sum() + 0.5 * (e * S.stress(e, C)).sum()
    E = torch.stack([energy(y[:, i]) for i in range(y.shape[1])])
    assert torch.isfinite(y).all() and (E.max() - E.min()) / E.mean() < 1e-2


def test_three_dimensional_stiffness_is_symmetric_positive_definite():
    m = CoeffNet3(factor=4, quad=2, stem=8, width=16, depth=1).eval(); torch.nn.init.normal_(m.head.weight, std=0.3)
    s = 0.5 * torch.randn(1, 1, 16, 16, 16).clamp(-1, 1); C = m(s)
    C = C[0] if isinstance(C, tuple) else C; M = (C.C if hasattr(C, "C") else C).double()
    assert M.shape[1] == 6 and M.shape[2] == 6 and M.shape[-1] == 8
    M = M.permute(0, 3, 4, 5, 1, 2)
    assert torch.allclose(M, M.transpose(-1, -2), atol=1e-5) and torch.linalg.eigvalsh(M).min() > 0
