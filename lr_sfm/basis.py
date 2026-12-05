"""Fixed local-support basis utilities for continuous trajectories."""

from __future__ import annotations

import torch


def clamped_bspline_basis(
    num_frames: int,
    num_control: int,
    degree: int = 3,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return a clamped B-spline design matrix ``[num_frames, num_control]``."""
    if num_control < 2:
        raise ValueError("num_control must be at least 2")
    degree = min(int(degree), num_control - 1)
    interior_count = num_control - degree - 1
    interior = (
        torch.arange(1, interior_count + 1, dtype=dtype, device=device)
        / float(interior_count + 1)
    )
    knots = torch.cat(
        [
            torch.zeros(degree + 1, dtype=dtype, device=device),
            interior,
            torch.ones(degree + 1, dtype=dtype, device=device),
        ]
    )
    # Predictions contain future frames 1..T.  The last observed position is
    # the implicit t=0 point and is not part of this array.
    t = (
        torch.arange(1, num_frames + 1, dtype=dtype, device=device)
        / float(num_frames)
    )

    basis = []
    for index in range(num_control):
        left = knots[index]
        right = knots[index + 1]
        basis.append(
            ((t >= left) & (t < right)).to(dtype)
        )
    basis[-1] = torch.where(
        t >= knots[num_control - 1],
        torch.ones_like(t),
        basis[-1],
    )
    basis = torch.stack(basis, dim=1)

    for order in range(1, degree + 1):
        next_basis = t.new_zeros(num_frames, num_control)
        for index in range(num_control):
            denom_left = knots[index + order] - knots[index]
            denom_right = knots[index + order + 1] - knots[index + 1]
            if float(denom_left) > 0:
                next_basis[:, index] += (
                    (t - knots[index]) / denom_left
                    * basis[:, index]
                )
            if float(denom_right) > 0:
                next_basis[:, index] += (
                    (knots[index + order + 1] - t) / denom_right
                    * basis[:, index + 1]
                )
        basis = next_basis
    return basis


def bspline_encode(
    trajectory: torch.Tensor,
    num_control: int,
    degree: int = 3,
    *,
    fixed_origin: bool = True,
) -> torch.Tensor:
    """Project ``[..., T, 2]`` onto clamped B-spline control points.

    When ``fixed_origin`` is true, the first control point is fixed at the
    last observed position (the origin in this coordinate system). Only the
    remaining control points are fitted.
    """
    if trajectory.shape[-2] < 2:
        raise ValueError("trajectory must have at least two frames")
    basis = clamped_bspline_basis(
        trajectory.shape[-2],
        num_control,
        degree,
        dtype=trajectory.dtype,
        device=trajectory.device,
    )
    if fixed_origin:
        free_basis = basis[:, 1:]
        free_coeff = torch.linalg.pinv(free_basis) @ trajectory
        origin = trajectory.new_zeros(*trajectory.shape[:-2], 1, 2)
        return torch.cat([origin, free_coeff], dim=-2)
    return torch.linalg.pinv(basis) @ trajectory


def bspline_decode(
    coefficients: torch.Tensor,
    num_frames: int,
    degree: int = 3,
) -> torch.Tensor:
    """Decode ``[..., C, 2]`` control points into ``[..., T, 2]`` frames."""
    basis = clamped_bspline_basis(
        num_frames,
        coefficients.shape[-2],
        degree,
        dtype=coefficients.dtype,
        device=coefficients.device,
    )
    return torch.einsum("tc,...cd->...td", basis, coefficients)


def bspline_fit_rmse(
    trajectory: torch.Tensor,
    num_control: int,
    degree: int = 3,
) -> torch.Tensor:
    """RMSE of the fixed-origin B-spline projection in trajectory space."""
    coeff = bspline_encode(trajectory, num_control, degree, fixed_origin=True)
    recon = bspline_decode(coeff, trajectory.shape[-2], degree)
    return (recon - trajectory).pow(2).mean().sqrt()
