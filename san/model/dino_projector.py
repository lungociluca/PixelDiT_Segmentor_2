"""Projector from frozen PixelDiT tokens to DINOv2-with-registers patch features
(MODEL.CONCEPT.MASK_HEAD.FEATURE_SPACE "dinov2_proj").

PixelDiT's own REPA projector was trained against DINOv2 ViT-B/14 *without*
registers, and only in the first training stage. Talk2DINO's released psi lives in
the space of the ViT-B/14 *with* registers. tools/fit_dino_projector.py refits the
same MLP, on frozen PixelDiT tokens, to that space, so psi can be used as released.
"""
import torch
from torch import nn


class DinoProjector(nn.Module):
    """PixelDiT's REPA MLP behind a fixed per-channel standardisation of its input
    (a few channels of a DiT's residual stream are far larger than the others).

    The buffers are saved with the weights. fitted_on = (PixelDiT block, noise level)
    the projector was fitted on, -1 while it is not fitted."""

    def __init__(self, in_dim: int, out_dim: int = 768, hidden_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.out_dim = out_dim
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.register_buffer("fitted_on", torch.tensor([-1.0, -1.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., in_dim) tokens of any dtype -> (..., out_dim) fp32."""
        with torch.autocast(x.device.type, enabled=False):
            return self.net((x.float() - self.in_mean) / self.in_std)

    @torch.no_grad()
    def init_from_repa(self, repa: nn.Sequential) -> None:
        """Start from PixelDiT's REPA projector: the same function of the raw tokens,
        whatever in_mean / in_std are (set them first)."""
        self.net.load_state_dict({k: v.float() for k, v in repa.state_dict().items()})
        first = self.net[0]
        first.bias += first.weight @ self.in_mean
        first.weight *= self.in_std

    def check_fitted(self, block: int, timestep: float) -> None:
        got_block, got_t = self.fitted_on.tolist()
        if got_block < 0:
            raise RuntimeError(
                "MODEL.CONCEPT.MASK_HEAD.FEATURE_SPACE 'dinov2_proj': MODEL.WEIGHTS holds no fitted projector "
                "(dino_projector.*). Make the checkpoint with tools/fit_dino_projector.py."
            )
        if int(got_block) != int(block) or abs(got_t - float(timestep)) > 1e-4:
            raise RuntimeError(
                f"The DINOv2 projector was fitted on PixelDiT block {int(got_block)} at noise level {got_t:.3f}; the "
                f"config reads block {block} at {timestep} (MASK_HEAD.LAYERS / CONCEPT.TIMESTEP). Refit it."
            )
