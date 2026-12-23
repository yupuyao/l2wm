"""Gaussian WEMReg and visual projection layers."""
import math
import torch
from torch import nn


class WEMReg(nn.Module):
    """Sliced exact empirical 1-D W2 squared to continuous N(0,1).

    Input [T,B,D]. Each time/direction independently compares the sorted B
    samples against Gaussian quantile-cell means, including the residual constant.
    """

    def __init__(self, num_proj=1024):
        super().__init__()
        if num_proj < 1:
            raise ValueError("num_proj must be positive")
        self.num_proj = num_proj
        self._cell_integral_cache = {}

    def _apply(self, fn, recurse=True):
        # Cached constants are not model state; discard stale device/dtype copies.
        self._cell_integral_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def sample_directions(self, proj):
        dtype = torch.float64 if proj.dtype == torch.float64 else torch.float32
        directions = torch.randn(proj.size(-1), self.num_proj, device=proj.device, dtype=dtype)
        return directions / directions.norm(p=2, dim=0).clamp_min(torch.finfo(dtype).tiny)

    @staticmethod
    def project(proj, directions):
        # Cast before the matmul, not after BF16 rounding of projected values.
        with torch.autocast(device_type=proj.device.type, enabled=False):
            dtype = torch.float64 if proj.dtype == torch.float64 else torch.float32
            return proj.to(dtype) @ directions.to(device=proj.device, dtype=dtype)

    def gaussian_cell_integral(self, n, device, dtype):
        """Return cell means and the residual needed for exact empirical W2^2."""
        if n < 1:
            raise ValueError(f"n must be positive, got {n}")
        device = torch.device(device)
        key = (n, device.type, device.index, dtype)
        if key not in self._cell_integral_cache:
            p = torch.arange(n + 1, dtype=torch.float64, device="cpu") / n
            normal = torch.distributions.Normal(torch.zeros((), dtype=torch.float64, device="cpu"),
                                                torch.ones((), dtype=torch.float64, device="cpu"))
            boundaries = normal.icdf(p)
            density = torch.exp(-0.5 * boundaries.square()) / math.sqrt(2 * math.pi)
            cell_means = n * (density[:-1] - density[1:])
            residual = 1.0 - cell_means.square().mean()
            self._cell_integral_cache[key] = (cell_means.to(device=device, dtype=dtype),
                                               residual.to(device=device, dtype=dtype))
        return self._cell_integral_cache[key]

    def loss_from_projections(self, projections):
        if projections.ndim != 3 or any(size < 1 for size in projections.shape):
            raise ValueError(f"projections must be nonempty [T,B,M], got {tuple(projections.shape)}")
        with torch.autocast(device_type=projections.device.type, enabled=False):
            dtype = torch.float64 if projections.dtype == torch.float64 else torch.float32
            projections = projections.to(dtype)
            cell_means, residual = self.gaussian_cell_integral(projections.size(1), projections.device, dtype)
            return (projections.sort(dim=1).values - cell_means[None, :, None]).square().mean() + residual

    def forward(self, proj, directions=None, return_projections=False):
        if proj.ndim != 3 or any(size < 1 for size in proj.shape):
            raise ValueError(f"proj must be nonempty [T,B,D], got {tuple(proj.shape)}")
        directions = self.sample_directions(proj) if directions is None else directions
        if directions.ndim != 2 or directions.size(0) != proj.size(-1) or directions.size(1) < 1:
            raise ValueError("directions must be [D,M] with M > 0")
        dtype = torch.float64 if proj.dtype == torch.float64 else torch.float32
        directions = directions.to(device=proj.device, dtype=dtype)
        projections = self.project(proj, directions)
        loss = self.loss_from_projections(projections)
        return (loss, projections, directions) if return_projections else loss

class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x):
        """
        x: (B*T, D)
        """
        return self.net(x)
