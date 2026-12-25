"""Training objective, built like PHASE's MHDDirectBFieldLoss: relative L2 over the trajectory for the primary
fields, an initial-time term, and terms on derived fields that amplify small-scale errors.

    PHASE:  u, B          +  vorticity, current density
    here:   v, strain     +  rotation rate (curl v), dilatation rate (div v), stress (C : strain)
"""
import torch
from . import physics


def rel(pred, target, eps=1e-12):
    """relative L2 norm over all dimensions but the batch, averaged over the batch (PHASE's LpLoss with p = 2)"""
    d = (pred - target).flatten(1).norm(dim=1)
    return (d / target.flatten(1).norm(dim=1).clamp_min(eps)).mean()


class WaveLoss(torch.nn.Module):
    def __init__(self, data=10.0, ic=1.0, w_v=1.0, w_e=5.0, rotation=2.0, dilatation=2.0, stress=5.0, derived=True):
        super().__init__()
        self.w = dict(data=data, ic=ic, w_v=w_v, w_e=w_e, rotation=rotation, dilatation=dilatation, stress=stress)
        self.derived, self.last_components = derived, {}

    def derived_fields(self, y, medium, kappa):
        """y [B,5,T,H,W] -> rotation rate, dilatation rate [B,1,T,H,W] and stress [B,3,T,H,W]"""
        b, _, t, h, w = y.shape
        f = y.permute(0, 2, 1, 3, 4).reshape(b * t, 5, h, w)
        lam, mu = physics.moduli(medium.repeat_interleave(t, 0), kappa.repeat_interleave(t, 0))
        back = lambda q: q.reshape(b, t, -1, h, w).permute(0, 2, 1, 3, 4)
        return back(physics.curl(f[:, :2])), back(physics.divergence(f[:, :2])), back(physics.stress(f[:, 2:], lam, mu))

    def forward(self, pred, target, medium, kappa):
        w = self.w
        c = {"v": rel(pred[:, :2], target[:, :2]), "e": rel(pred[:, 2:], target[:, 2:]),
             "ic": rel(pred[:, :, 0], target[:, :, 0])}
        loss = w["data"] * (w["w_v"] * c["v"] + w["w_e"] * c["e"]) + w["ic"] * c["ic"]
        if self.derived:
            dp, dt = self.derived_fields(pred, medium, kappa), self.derived_fields(target, medium, kappa)
            c["rotation"], c["dilatation"], c["stress"] = rel(dp[0], dt[0]), rel(dp[1], dt[1]), rel(dp[2], dt[2])
            loss = loss + w["rotation"] * c["rotation"] + w["dilatation"] * c["dilatation"] + w["stress"] * c["stress"]
        self.last_components = {k: float(v.detach()) for k, v in c.items()}
        return loss
