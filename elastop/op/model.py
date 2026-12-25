"""Operator-predicting model: a convolutional network reads the fine-scale log-stiffness map and returns, for every
node of a coarse grid, a symmetric positive definite stiffness matrix and a positive inverse density.  The coarse
spectral solver (op/spectral.py) run with these coefficients is the prediction; the network never sees the wave
field, so one set of coefficients serves any load, initial state and time horizon.

Parametrisation: C = L exp(A) L^T with L the Cholesky factor of the point-sampled isotropic stiffness and A a
symmetric 3x3 matrix; inverse density = exp(d).  The last layer starts at zero, so training starts from the
classical point-sampled coarse model.  (Small network written here; nothing published covers this map for solids.)
"""
import math
import torch
from torch import nn
from . import spectral as S

IDX = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=1, padding_mode="circular"); self.b = nn.Conv2d(c, c, 3, padding=1, padding_mode="circular")
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.b(torch.nn.functional.gelu(self.n2(self.a(torch.nn.functional.gelu(self.n1(x))))))


class CoeffNet(nn.Module):
    def __init__(self, factor=8, width=(32, 64, 128), depth=4, density=True, anisotropic=True, limit=2.0, stencil=1, quad=1, cgrid=0):
        """quad = p > 1: the stiffness is predicted on a grid p times finer than the solution grid (S.QuadOp); `factor` stays
        the ratio of the fine map to the solution grid."""
        super().__init__()
        self.quad = quad; self.cgrid = cgrid; factor = factor // quad                # from here on: ratio of the fine map to the grid of the coefficients
        n_down = int(round(math.log2(factor)))
        assert 2 ** n_down == factor
        w = list(width) + [width[-1]] * max(0, n_down - len(width) + 1)
        layers = [nn.Conv2d(2, w[0], 3, padding=1, padding_mode="circular")]
        for i in range(n_down):                                 # output node j sits on input node 2j: coarse nodes coincide with fine nodes
            layers += [Block(w[i]), nn.Conv2d(w[i], w[i + 1], 3, stride=2, padding=1, padding_mode="circular")]
        layers += [Block(w[n_down]) for _ in range(depth)]
        self.net = nn.Sequential(*layers)
        self.head = nn.Conv2d(w[n_down], 7 + 9 * (stencil * stencil - 1), 1)                     # 6 + 1 per node, 3x3 per neighbour in the stencil
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.factor, self.density, self.anisotropic, self.limit, self.stencil = factor, density, anisotropic, limit, stencil

    def baseline(self, s):
        """point-sampled isotropic stiffness at the coarse nodes, [B,3,3,nc,nc]"""
        lam, mu = S.lame(torch.exp(s[..., ::self.factor, ::self.factor]))
        return S.iso(lam, mu)

    def forward(self, s):
        """s [B,1,nf,nf]: log Young modulus of the fine medium -> C [B,3,3,nc,nc], inverse density [B,1,nc,nc]"""
        scale = s.flatten(1).abs().amax(dim=1).clamp_min(1e-6).view(-1, 1, 1, 1)                  # half the log contrast
        h = self.head(self.net(torch.cat([s / scale, scale.expand_as(s)], 1)))
        if self.cgrid:                                           # coefficients on a grid of any size (e.g. 1.5 times the solution grid): raw output resampled, baseline = low-passed log stiffness
            h = S.lowpass(h, self.cgrid) if self.cgrid < h.shape[-1] else S.upsample(h, self.cgrid)
        h = self.limit * torch.tanh(h / self.limit)                                                # bounded corrections keep the time step bounded
        C0 = S.iso(*S.lame(torch.exp(S.lowpass(s, self.cgrid)))) if self.cgrid else self.baseline(s)
        if not self.anisotropic:                                                                   # ablation: two scalars rescale the isotropic stiffness
            lam, mu = S.lame(torch.exp(s[..., ::self.factor, ::self.factor]))
            C = S.iso(lam * torch.exp(h[:, 0:1]), mu * torch.exp(h[:, 1:2]))
        else:
            A = torch.zeros(*h.shape[:1], *h.shape[2:], 3, 3, device=h.device, dtype=h.dtype)
            for c, (i, j) in enumerate(IDX):
                A[..., i, j] = A[..., j, i] = h[:, c]
            L = torch.linalg.cholesky(C0.permute(0, 3, 4, 1, 2))
            if self.stencil == 1:
                C = (L @ torch.linalg.matrix_exp(A) @ L.transpose(-1, -2)).permute(0, 3, 4, 1, 2)
            else:                                                                                  # factor A_d = W_d L^T; centre W = exp(A / 2), neighbours start at zero
                K = self.stencil ** 2
                W = h[:, 7:].permute(0, 2, 3, 1).unflatten(-1, (K - 1, 3, 3))                      # [B,n,n,K-1,3,3]
                W = torch.cat([W[..., :K // 2, :, :], torch.linalg.matrix_exp(0.5 * A).unsqueeze(-3), W[..., K // 2:, :, :]], -3)
                F = W @ L.transpose(-1, -2).unsqueeze(-3)                                          # [B,n,n,K,m=3,3]
                C = S.StencilOp(F.permute(0, 4, 5, 3, 1, 2), self.stencil)
        if self.quad > 1:                                        # unit density; the solver interpolates the strain to this grid
            return S.QuadOp(C), None
        rinv = torch.exp(h[:, 6:7]) if self.density else torch.ones_like(h[:, 6:7])
        return C, rinv


@torch.no_grad()
def wave_speed(C, rinv, iters=12):
    """upper bound of the wave speed of the coarse model, for the time step.  Per-node stiffness: largest eigenvalue;
    stencil operator: largest eigenvalue of rinv K by power iteration, expressed as the speed with the same bound."""
    if isinstance(C, S.QuadOp) and torch.is_tensor(C.C):         # the low-passed product is bounded by the largest eigenvalue on the finer grid
        C, rinv = C.C, None
    if torch.is_tensor(C):
        lam = torch.linalg.eigvalsh(C.permute(0, 3, 4, 1, 2))[..., -1]
        return (lam.amax() * (1.0 if rinv is None else rinv.amax())).sqrt().item()
    n = rinv.shape[-1]
    x = torch.randn(rinv.shape[0], 2, n, n, device=rinv.device, dtype=rinv.dtype)
    for _ in range(iters):
        x = x / x.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        y = -rinv * S.div(S.stress(S.grad(x), C)); x = y
    return 1.15 * y.flatten(1).norm(dim=1).amax().sqrt().item() / (math.sqrt(2.0) * math.pi * n)


@torch.no_grad()
def tight_speed(C, rinv, n, iters=40, safety=0.6):
    """Speed c such that the time step 0.3 / (n c) of spectral.steps_per_frame equals `safety` times the leapfrog
    stability limit 2 / sqrt(lambda_max(rinv K)) of this very operator (power iteration, 3 % margin): one rule for
    classical and learned operators alike, instead of bounds from the entries of the stiffness."""
    B = (C.C if isinstance(C, S.QuadOp) and torch.is_tensor(C.C) else C)
    B = B[0] if isinstance(B, tuple) else (B if torch.is_tensor(B) else B.A)
    x = torch.randn(B.shape[0], 2, n, n, device=B.device, dtype=B.dtype)
    r = 1.0 if rinv is None else rinv
    for _ in range(iters):
        x = x / x.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        x = -r * S.div(S.stress(S.grad(x), C))
    lam = 1.03 * x.flatten(1).norm(dim=1).amax().item()
    return 0.3 * math.sqrt(lam) / (2.0 * safety * n)
