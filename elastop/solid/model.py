"""Solid-mechanics operator: the PHASE model with the Helmholtz projection replaced by the constraints of
elastodynamics (compatible strain, conserved momentum)."""
import os, sys
import torch
_root = os.path.dirname(os.path.abspath(__file__)) + "/../.."
for q in (_root + "/external/poseidon", _root + "/external/PHASE/src"):
    if q not in sys.path:
        sys.path.insert(0, q)
from . import phase_patched as P
from .physics import Compat

N_STATE = 5          # (v_x, v_y, e_xx, e_yy, sqrt2 e_xy)


class SolidOperator(P.PoseidonMHDReFinetune):
    """G(Y0, medium, t, kappa) -> Y(t).  Channels 0-1 (velocity) reuse Poseidon's velocity slices; channels 2-4
    (strain) are new, as the magnetic field is in PHASE.  `constraints` switches the hard projection."""

    def __init__(self, pretrained=True, cond="gated", constraints=True, image_size=128, log_kappa_stats=(1.0, 0.6), residual=True, correction=0.0):
        super().__init__(
            poseidon_model="camlab-ethz/Poseidon-T", load_pretrained_poseidon=pretrained, image_size=image_size, out_channels=N_STATE,
            num_static_channels=1 + (cond == "channel"), magnetic_channel_indices=[4, 5, 6],
            magnetic_input_init="mean_velocity", magnetic_output_init="mean_velocity",
            velocity_residual=correction > 0, magnetic_residual=residual,
            velocity_residual_scale=correction or 1.0, magnetic_residual_scale=correction or 1.0, helmholtz_projection=False,
            fallback_poseidon_num_channels=8 + (cond == "channel"), fallback_poseidon_num_out_channels=7,
            fallback_poseidon_depths=[4, 4, 4, 4], window_size=16,
            re_conditioning_enabled=(cond == "gated"), re_conditioning_type="deep_adapter_output_film",
            log_re_mean=log_kappa_stats[0], log_re_std=log_kappa_stats[1], include_rem=False,
        )
        self.cond, self.constraints = cond, constraints
        self.compat = Compat(image_size)
        self.register_buffer("lk_mean", torch.tensor(float(log_kappa_stats[0])), persistent=False)
        self.register_buffer("lk_std", torch.tensor(float(log_kappa_stats[1])), persistent=False)

    def project_fields_helmholtz(self, fields):                 # name kept from PHASE; called on every output
        if not self.constraints:
            return fields
        v = fields[:, :2] - fields[:, :2].mean(dim=(-2, -1), keepdim=True)       # zero total momentum
        return torch.cat([v, self.compat(fields[:, 2:5])], dim=1)

    def forward(self, x, time=None, re=None, rem=None):
        """x: [B, 5 + 1, H, W] or PHASE's trajectory layout [B, 3 + 5 + 1, T, H, W]; re: stiffness contrast [B]."""
        if self.cond == "channel":                               # naive conditioning: the contrast as an input channel
            z = ((torch.log10(re.float()) - self.lk_mean) / self.lk_std).view(-1, *([1] * (x.dim() - 1)))
            x = torch.cat([x, z.expand(-1, 1, *x.shape[2:]).to(x.dtype)], dim=1)
        return super().forward(x, time=time, re=re, rem=rem)
