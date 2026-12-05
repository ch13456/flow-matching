"""SFM driving dynamics with a time-varying spline desired velocity."""

import math

import torch
from torch import nn


def sfm_geometry_from_state(state):
    frames, knots, dt, tau = state["sfm_decoder.geometry"].detach().cpu().tolist()
    return int(frames), int(knots), float(dt), float(tau)


class SFMFunctionDecoder(nn.Module):
    """Solve p'=v, v'=(u(t)-v)/tau with fixed tau and spline u(t).

    Each parameter pair gives the x and y coefficients of one spline basis
    function. The future endpoint follows from the integrated dynamics.
    """

    def __init__(self, frames, knots=4, dt=0.4, tau=0.5):
        super().__init__()
        if frames < 2 or not 1 <= knots <= frames:
            raise ValueError("Require 1 <= sfm_knots <= pred_len and pred_len >= 2")
        if not math.isfinite(dt) or not math.isfinite(tau) or min(dt, tau) <= 0:
            raise ValueError("SFM frame interval and relaxation time must be positive")
        self.frames = frames
        self.knots = knots
        self.dt = dt
        self.tau = tau
        self.horizon = frames * dt
        self.degree = min(3, knots - 1)
        self.register_buffer("geometry", torch.tensor([frames, knots, dt, tau], dtype=torch.float64))

        breaks = torch.linspace(0.0, self.horizon, knots - self.degree + 1, dtype=torch.float64)
        self.register_buffer("breaks", breaks, persistent=False)
        spline_knots = torch.cat([
            breaks[:1].expand(self.degree + 1), breaks[1:-1],
            breaks[-1:].expand(self.degree + 1),
        ])
        self.register_buffer("spline_knots", spline_knots, persistent=False)
        self.register_buffer("parameter_mean", torch.zeros(knots, 2))
        self.register_buffer("parameter_scale", torch.ones(knots, 2))
        times = torch.arange(1, frames + 1, dtype=torch.float64) * dt
        design = self._response(times)
        self.register_buffer("initial_response", self._initial_response(times), persistent=False)
        self.register_buffer("design", design, persistent=False)
        self.register_buffer("fit_matrix", torch.linalg.pinv(design, rtol=1e-8), persistent=False)

    def _spline(self, times):
        t = times.unsqueeze(-1)
        knots = self.spline_knots
        basis = ((t >= knots[:-1]) & (t < knots[1:])).to(times.dtype)
        for degree in range(1, self.degree + 1):
            left = knots[degree:-1] - knots[:-degree - 1]
            right = knots[degree + 1:] - knots[1:-degree]
            # Repeated clamped knots contribute zero on their empty spans.
            left_weight = (t - knots[:-degree - 1]) / torch.where(left > 0, left, 1.0)
            right_weight = (knots[degree + 1:] - t) / torch.where(right > 0, right, 1.0)
            basis = left_weight * (left > 0) * basis[..., :-1] + right_weight * (right > 0) * basis[..., 1:]
        last = torch.zeros_like(basis)
        last[..., -1] = 1
        return torch.where(t == self.horizon, last, basis)

    def _response(self, times):
        """Integrals of (1 - exp(-(t-u)/tau)) B_j(u) on spline spans."""
        left = self.breaks[:-1]
        right = torch.minimum(times[:, None], self.breaks[1:])
        half = (right - left).clamp_min(0) / 2
        # Eight-point Gauss-Legendre quadrature on each occupied spline span.
        nodes = times.new_tensor([
            -0.9602898565, -0.7966664774, -0.5255324099, -0.1834346425,
            0.1834346425, 0.5255324099, 0.7966664774, 0.9602898565,
        ])
        weights = times.new_tensor([
            0.1012285363, 0.2223810345, 0.3137066459, 0.3626837834,
            0.3626837834, 0.3137066459, 0.2223810345, 0.1012285363,
        ])
        u = left[None, :, None] + half[..., None] * (1 + nodes)
        kernel = -torch.expm1(-(times[:, None, None] - u).clamp_min(0) / self.tau)
        return (self._spline(u) * (half[..., None] * weights * kernel)[..., None]).sum(dim=(1, 2))

    def _initial_response(self, times):
        return -self.tau * torch.expm1(-times / self.tau)

    def initial_velocity(self, obs):
        positions = obs[..., 2:4] if obs.shape[-1] >= 4 else obs[..., :2]
        return (positions[:, -1] - positions[:, -2]) / self.dt

    def fit_parameters(self, obs, future):
        """Fit the same desired-velocity coefficients used at inference."""
        if obs.ndim != 3 or future.shape != (obs.shape[0], self.frames, 2):
            raise ValueError("SFM fitting requires ego observations and [B, pred_len, 2] futures")
        velocity = self.initial_velocity(obs.to(self.fit_matrix))
        base = self.initial_response[None, :, None] * velocity[:, None]
        residual = future.to(self.fit_matrix) - base
        return torch.einsum("kt,btd->bkd", self.fit_matrix.to(residual), residual).to(future)

    def normalize(self, parameters):
        return (parameters - self.parameter_mean) / self.parameter_scale

    def denormalize(self, parameters):
        return parameters * self.parameter_scale + self.parameter_mean

    def _times(self, times):
        values = torch.as_tensor(times, device=self.breaks.device, dtype=self.breaks.dtype).atleast_1d()
        if values.ndim != 1:
            raise ValueError("SFM evaluation expects a scalar or a vector of times")
        tolerance = 1e-7 * max(1.0, self.horizon)
        if not torch.isfinite(values).all() or ((values < -tolerance) | (values > self.horizon + tolerance)).any():
            raise ValueError("SFM evaluation times must be within the prediction horizon")
        return values.clamp(0, self.horizon)

    def decode(self, obs, parameters, times=None):
        if times is None:
            initial, design = self.initial_response, self.design
        else:
            values = self._times(times)
            initial, design = self._initial_response(values), self._response(values)
        velocity = self.initial_velocity(obs).reshape(
            obs.shape[0], *([1] * (parameters.ndim - 3)), 1, 2,
        )
        return initial.to(parameters)[..., None] * velocity + design.to(parameters) @ parameters

    def desired_velocity(self, parameters, times):
        basis = self._spline(self._times(times)).to(parameters)
        return basis @ parameters


class GeneratedSFMFunction:
    """A batch of sampled SFM functions in local trajectory coordinates."""

    def __init__(self, decoder, obs, parameters):
        self.decoder = decoder
        self.obs = obs
        self.parameters = parameters

    def __call__(self, times=None):
        return self.decoder.decode(self.obs, self.parameters, times)

    def desired_velocity(self, times):
        return self.decoder.desired_velocity(self.parameters, times)
