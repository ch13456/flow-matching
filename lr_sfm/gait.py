"""Single-pedestrian gait-biomechanics prior for trajectory flow matching.

This module follows the gait-biomechanics formulation used by:

    Real-Time Short-Term Pedestrian Trajectory Prediction Based on Gait
    Biomechanics (Sensors, 2022)

The unicycle state is driven by a baseline motion trend plus a periodic gait
modulation:

    dx/dt = v(t) cos(phi(t))
    dy/dt = v(t) sin(phi(t))
    dphi/dt = omega(t)
    dv/dt = a_t(t)

The modulated speed is differentiable and its tangential acceleration is
computed analytically.  RK4 integration makes the trajectory and kinematic
state satisfy the differential equations by construction.  Only the ego
history is used; neighbours and maps are intentionally ignored in this prior.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .prior import HistoryDenoiser


def _gait_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


class GaitBiomechanicsPrior(nn.Module):
    """History-conditioned unicycle prior with periodic gait modulation."""

    def __init__(
        self,
        *,
        past_frames: int = 8,
        future_frames: int = 12,
        num_modes: int | None = 20,
        hidden_dim: int = 64,
        mode_dim: int = 16,
        dropout: float = 0.1,
        denoiser_max_delta: float = 0.15,
        gait_dt: float = 0.4,
        max_speed_log: float = 0.35,
        max_speed_trend: float = 0.8,
        max_turn_rate_delta: float = 0.8,
        min_frequency_hz: float = 0.65,
        max_frequency_hz: float = 2.5,
        rk4_substeps: int = 2,
    ) -> None:
        super().__init__()
        if num_modes is not None and num_modes < 1:
            raise ValueError("num_modes must be positive")
        if gait_dt <= 0:
            raise ValueError("gait_dt must be positive")
        if rk4_substeps < 1:
            raise ValueError("rk4_substeps must be positive")
        if min_frequency_hz <= 0 or max_frequency_hz < min_frequency_hz:
            raise ValueError("invalid gait frequency range")
        self.past_frames = int(past_frames)
        self.future_frames = int(future_frames)
        self.num_modes = num_modes
        self.gait_dt = float(gait_dt)
        self.max_speed_log = float(max_speed_log)
        self.max_speed_trend = float(max_speed_trend)
        self.max_turn_rate_delta = float(max_turn_rate_delta)
        self.min_frequency_hz = float(min_frequency_hz)
        self.max_frequency_hz = float(max_frequency_hz)
        self.rk4_substeps = int(rk4_substeps)

        self.denoiser = HistoryDenoiser(
            past_frames=past_frames,
            max_delta=denoiser_max_delta,
        )
        self.denoiser_frozen = False
        self.register_buffer("length_scale", torch.tensor(1.0))
        mode_count = 1 if num_modes is None else num_modes
        self.mode_embedding = nn.Parameter(
            torch.randn(mode_count, mode_dim) * 0.02
        )
        self.history_context = _gait_mlp(
            4 * past_frames,
            hidden_dim,
            hidden_dim,
            dropout,
        )
        self.control_head = _gait_mlp(
            hidden_dim + mode_dim,
            hidden_dim,
            8,
            dropout,
        )

    @staticmethod
    def _history_state(
        clean: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Estimate last heading, speed, and heading rate from ego history."""
        step = torch.diff(clean, dim=1)
        heading = torch.atan2(step[..., 1], step[..., 0])
        if heading.shape[1] > 1:
            heading_delta = torch.atan2(
                torch.sin(heading[:, 1:] - heading[:, :-1]),
                torch.cos(heading[:, 1:] - heading[:, :-1]),
            )
            heading_unwrapped = torch.cat(
                [heading[:, :1], heading[:, :1] + heading_delta.cumsum(1)],
                dim=1,
            )
        else:
            heading_unwrapped = heading
        speed = step.norm(dim=-1) / dt
        last_heading = heading_unwrapped[:, -1]
        last_speed = speed[:, -min(3, speed.shape[1]):].mean(dim=1)
        turn_window = min(3, heading_unwrapped.shape[1] - 1)
        heading_rate = (
            heading_unwrapped[:, -1] - heading_unwrapped[:, -1 - turn_window]
        ) / (turn_window * dt)
        return last_heading, last_speed, heading_rate

    def _gait_controls(
        self,
        clean: torch.Tensor,
        mode_count: int,
    ) -> dict[str, torch.Tensor]:
        """Decode physically bounded baseline gait controls for every mode."""
        velocity = torch.diff(
            clean, dim=1, prepend=clean[:, :1]
        )
        features = torch.cat(
            [clean.flatten(1), velocity.flatten(1)], dim=-1
        )
        history = self.history_context(features)                 # [B,H]
        modes = self.mode_embedding[:mode_count].unsqueeze(0).expand(
            clean.shape[0], -1, -1
        )
        pairs = torch.cat(
            [history[:, None].expand_as(modes), modes], dim=-1
        )
        raw = torch.tanh(self.control_head(pairs))               # [B,K,8]

        last_heading, observed_speed, observed_turn = self._history_state(
            clean, self.gait_dt
        )
        speed_base = (
            observed_speed.clamp_min(0.05)[:, None]
            * torch.exp(self.max_speed_log * raw[..., 0])
        )
        speed_trend = self.max_speed_trend * raw[..., 1]
        speed_amplitude = speed_base * (0.18 + 0.10 * raw[..., 2])

        # Half-sample-rate is the maximum observable oscillation frequency.
        frequency_upper = min(
            self.max_frequency_hz,
            0.48 / self.gait_dt,
        )
        frequency = self.min_frequency_hz + (
            max(self.min_frequency_hz, frequency_upper) - self.min_frequency_hz
        ) * ((raw[..., 5] + 1.0) * 0.5)
        return {
            "speed_base": speed_base,
            "speed_trend": speed_trend,
            "speed_amplitude": speed_amplitude,
            "frequency": frequency,
            "speed_phase": math.pi * raw[..., 6],
            "heading_phase": math.pi * raw[..., 7],
            "turn_rate": (
                observed_turn[:, None]
                + self.max_turn_rate_delta * raw[..., 3]
            ),
            "turn_amplitude": 0.01 + 0.04 * (
                (raw[..., 4] + 1.0) * 0.5
            ),
            "initial_heading": last_heading[:, None],
            "observed_speed": observed_speed[:, None],
        }

    def _integrate_unicycle(
        self,
        controls: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """RK4-integrate the ODE and return position/velocity/heading/accel."""
        batch, modes = controls["speed_base"].shape
        dt = self.gait_dt

        def speed_and_acceleration(
            time: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            phase = (
                2.0 * math.pi * controls["frequency"] * time
                + controls["speed_phase"]
            )
            raw_speed = (
                controls["speed_base"]
                + controls["speed_trend"] * time
                + controls["speed_amplitude"] * torch.sin(phase)
            )
            speed = F.softplus(raw_speed) + 1e-3
            acceleration = torch.sigmoid(raw_speed) * (
                controls["speed_trend"]
                + controls["speed_amplitude"]
                * 2.0
                * math.pi
                * controls["frequency"]
                * torch.cos(phase)
            )
            return speed, acceleration

        def omega(time: torch.Tensor) -> torch.Tensor:
            phase = (
                2.0 * math.pi * controls["frequency"] * time
                + controls["heading_phase"]
            )
            return (
                controls["turn_rate"]
                + controls["turn_amplitude"] * torch.cos(phase)
            )

        initial_speed, _ = speed_and_acceleration(
            controls["speed_base"].new_zeros(batch, modes)
        )
        state = torch.stack(
            [
                controls["speed_base"].new_zeros(batch, modes),
                controls["speed_base"].new_zeros(batch, modes),
                controls["initial_heading"].expand(batch, modes),
                initial_speed,
            ],
            dim=-1,
        )

        def derivative(
            time: torch.Tensor,
            current: torch.Tensor,
        ) -> torch.Tensor:
            heading = current[..., 2]
            speed = current[..., 3]
            _, acceleration = speed_and_acceleration(time)
            return torch.stack(
                [
                    speed * torch.cos(heading),
                    speed * torch.sin(heading),
                    omega(time),
                    acceleration,
                ],
                dim=-1,
            )

        positions: list[torch.Tensor] = []
        speeds: list[torch.Tensor] = []
        headings: list[torch.Tensor] = []
        accelerations: list[torch.Tensor] = []
        step_dt = dt / self.rk4_substeps
        for frame in range(self.future_frames):
            for substep in range(self.rk4_substeps):
                time_start = frame * dt + substep * step_dt
                time_mid = time_start + 0.5 * step_dt
                time_end = time_start + step_dt
                t_start = controls["speed_base"].new_full(
                    (batch, modes), time_start
                )
                t_mid = controls["speed_base"].new_full(
                    (batch, modes), time_mid
                )
                t_end = controls["speed_base"].new_full(
                    (batch, modes), time_end
                )
                k1 = derivative(t_start, state)
                k2 = derivative(t_mid, state + 0.5 * step_dt * k1)
                k3 = derivative(t_mid, state + 0.5 * step_dt * k2)
                k4 = derivative(t_end, state + step_dt * k3)
                state = state + step_dt * (
                    k1 + 2.0 * k2 + 2.0 * k3 + k4
                ) / 6.0
            frame_time = controls["speed_base"].new_full(
                (batch, modes), (frame + 1) * dt
            )
            _, acceleration = speed_and_acceleration(frame_time)
            positions.append(state[..., :2])
            speeds.append(state[..., 3])
            headings.append(state[..., 2])
            accelerations.append(acceleration)
        return (
            torch.stack(positions, dim=2),
            torch.stack(speeds, dim=2),
            torch.stack(headings, dim=2),
            torch.stack(accelerations, dim=2),
        )

    def forward(
        self,
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None = None,  # noqa: ARG002
        neighbor_mask: torch.Tensor | None = None,  # noqa: ARG002
        clean_history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if history.dim() != 3 or history.shape[-1] != 2:
            raise ValueError("history must be [B, T, 2]")
        if clean_history is None:
            if self.denoiser_frozen:
                self.denoiser.eval()
            clean = self.denoiser(history)
        else:
            clean = clean_history
        mode_count = 1 if self.num_modes is None else self.num_modes
        controls = self._gait_controls(clean, mode_count)
        position, speed, heading, acceleration = self._integrate_unicycle(
            controls
        )

        origin = position.new_zeros(position.shape[:3] + (2,))
        displacement = torch.diff(
            torch.cat([origin, position], dim=2), dim=2
        )
        expected_displacement = (
            speed.unsqueeze(-1)
            * torch.stack(
                [torch.cos(heading), torch.sin(heading)], dim=-1
            )
            * self.gait_dt
        )
        physical_displacement_loss = F.mse_loss(
            displacement, expected_displacement
        )
        physical_speed_loss = F.mse_loss(
            torch.diff(
                torch.cat([speed[:, :, :1] * 0.0, speed], dim=2),
                dim=2,
            ) / self.gait_dt,
            acceleration,
        )

        trajectory = position * self.length_scale
        if self.num_modes is None:
            trajectory = trajectory[:, 0]
        smoothness = (
            trajectory[..., 2:, :]
            - 2.0 * trajectory[..., 1:-1, :]
            + trajectory[..., :-2, :]
        ).pow(2).mean()
        info = {
            "clean_history": clean,
            "residual": history - clean,
            "scorer_logits": None,
            "mode_mixture": True,
            "function_smoothness": smoothness,
            "physics_loss": physical_displacement_loss + physical_speed_loss,
            "gait_displacement_loss": physical_displacement_loss,
            "gait_acceleration_loss": physical_speed_loss,
            "gait_controls": controls,
            "gait_speed": speed,
            "gait_heading": heading,
            "gait_acceleration": acceleration,
        }
        return trajectory, info

    def masked_reconstruction(
        self,
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None = None,  # noqa: ARG002
        neighbor_mask: torch.Tensor | None = None,  # noqa: ARG002
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Hold out one observed frame using ego history only."""
        batch, frames = history.shape[:2]
        if frames < 3:
            return history.new_zeros(())
        index = torch.randint(
            0,
            frames - 1,
            (batch,),
            device=history.device,
            generator=generator,
        )
        rows = torch.arange(batch, device=history.device)
        masked = history.clone()
        masked[rows, index] = 0.0
        frame_mask = history.new_ones(batch, frames, 1)
        frame_mask[rows, index] = 0.0
        clean = self.denoiser(masked, frame_mask=frame_mask)
        return F.l1_loss(clean[rows, index], history[rows, index])

