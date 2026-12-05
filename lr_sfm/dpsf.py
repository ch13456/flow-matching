"""Social-force rollout with generated pairwise, time-dependent strengths."""

import torch
from torch import nn
from .environment import WallRepulsion


def dpsf_geometry_from_state(state):
    values = state["dpsf_decoder.geometry"].detach().cpu().tolist()
    if len(values) == 2:
        return int(values[0]), float(values[1]), None
    if len(values) == 3:
        return int(values[0]), float(values[1]), int(values[2])
    raise ValueError("Unsupported DPSF checkpoint geometry")


class DPSFFunctionDecoder(nn.Module):
    """Generate a goal, speed, response time and k_ij at each prediction step.

    Pair channels follow neighbors sorted by last-observed distance. Passing
    max_neighbors=None retains the scalar-strength layout of old checkpoints.
    """

    scalar_count = 4

    def __init__(self, frames: int, dt: float, max_neighbors: int | None = 15,
                 wall_environment: bool = False, wall_decay: float = 0.3):
        super().__init__()
        if frames < 2 or not 0 < dt < float("inf"):
            raise ValueError("DPSF requires two future frames and a positive time step")
        if max_neighbors is not None and max_neighbors < 0:
            raise ValueError("DPSF neighbor capacity must be non-negative")
        self.frames = frames
        self.dt = dt
        self.legacy = max_neighbors is None
        self.max_neighbors = 15 if self.legacy else int(max_neighbors)
        self.parameter_count = 5 if self.legacy else self.scalar_count + self.max_neighbors * frames
        self.goal_scale = frames * dt
        geometry = [frames, dt] if self.legacy else [frames, dt, self.max_neighbors]
        self.register_buffer("geometry", torch.tensor(geometry, dtype=torch.float64))
        self.register_buffer("parameter_mean", torch.zeros(self.parameter_count))
        self.register_buffer("parameter_scale", torch.ones(self.parameter_count))
        self.wall_force = WallRepulsion(wall_decay) if wall_environment else None

    def _initial_velocity(self, obs):
        positions = obs[..., 2:4] if obs.shape[-1] >= 4 else obs[..., :2]
        return (positions[:, -1] - positions[:, -2]) / self.dt

    def _neighbors(self, obs, neighbor_obs, neighbor_mask):
        """Return padded, distance-ordered neighbors from the observation window."""
        batch = obs.shape[0]
        last = obs.new_zeros(batch, self.max_neighbors, 2)
        velocity = torch.zeros_like(last)
        valid = torch.zeros(batch, self.max_neighbors, dtype=torch.bool, device=obs.device)
        if neighbor_obs is None or neighbor_obs.shape[1] == 0 or self.max_neighbors == 0:
            return last, velocity, valid

        observed_last = neighbor_obs[..., -1, :2]
        observed_velocity = (observed_last - neighbor_obs[..., -2, :2]) / self.dt
        if neighbor_mask is None:
            observed_valid = torch.ones_like(observed_last[..., 0], dtype=torch.bool)
        elif neighbor_mask.ndim == 3:
            observed_valid = neighbor_mask[..., -1].bool()
            observed_velocity = observed_velocity.masked_fill(
                ~neighbor_mask[..., -2, None].bool(), 0.0,
            )
        else:
            observed_valid = neighbor_mask.bool()
        distance = observed_last.norm(dim=-1).masked_fill(~observed_valid, float("inf"))
        order = distance.argsort(dim=-1, stable=True)[:, :self.max_neighbors]
        index = order[..., None].expand(-1, -1, 2)
        count = order.shape[1]
        last[:, :count] = observed_last.gather(1, index)
        velocity[:, :count] = observed_velocity.gather(1, index)
        valid[:, :count] = observed_valid.gather(1, order)
        return last.masked_fill(~valid[..., None], 0.0), velocity.masked_fill(~valid[..., None], 0.0), valid

    @staticmethod
    def _goal_direction(position, goal):
        offset = goal - position
        return offset / offset.norm(dim=-1, keepdim=True).clamp_min(0.15)

    @staticmethod
    def _pair_forces(position, velocity, direction, neighbors, neighbor_velocity, valid):
        offset = neighbors - position.unsqueeze(-2)
        distance = offset.norm(dim=-1, keepdim=True)
        unit = offset / distance.clamp_min(1e-6)
        speed = velocity.norm(dim=-1, keepdim=True)
        heading = torch.where(speed > 0.05, velocity / speed.clamp_min(1e-6), direction)
        frontal = (heading.unsqueeze(-2) * unit).sum(dim=-1) >= 0.5
        active = valid & frontal & (distance.squeeze(-1) <= 2.1) & (distance.squeeze(-1) > 1e-6)
        closing = ((velocity.unsqueeze(-2) - neighbor_velocity) * unit).sum(dim=-1, keepdim=True)
        approach = 0.5 + 0.5 * torch.sigmoid(closing / 0.5)
        force = -unit * approach * torch.exp(-distance / 0.6)
        return force * active.unsqueeze(-1), active

    def parameters_from_samples(self, samples):
        raw = samples * self.parameter_scale + self.parameter_mean
        goal = raw[..., :2] * self.goal_scale
        speed = 4.0 * raw[..., 2:3].sigmoid()
        tau = 0.2 + 1.8 * raw[..., 3:4].sigmoid()
        strength = 8.0 * raw[..., self.scalar_count:].sigmoid()
        if self.legacy:
            strength = strength[..., None].expand(*raw.shape[:-1], self.max_neighbors, self.frames)
        else:
            strength = strength.reshape(*raw.shape[:-1], self.max_neighbors, self.frames)
        return goal, speed, tau, strength

    def decode(self, obs, samples, *, times=None, neighbor_obs=None, neighbor_mask=None,
               return_interactions=False, wall_segments=None, wall_mask=None):
        goal, speed, tau, strength = self.parameters_from_samples(samples)
        position = torch.zeros_like(goal)
        velocity = self._initial_velocity(obs)[:, None, :].expand_as(goal)
        last, neighbor_velocity, valid = self._neighbors(obs, neighbor_obs, neighbor_mask)
        alpha = -torch.expm1(-self.dt / tau)
        positions, interaction_masks = [], []
        for step in range(self.frames):
            neighbors = last + step * self.dt * neighbor_velocity
            direction = self._goal_direction(position, goal)
            pair_force, active = self._pair_forces(
                position, velocity, direction, neighbors[:, None], neighbor_velocity[:, None], valid[:, None],
            )
            force = (pair_force * strength[..., step].unsqueeze(-1)).sum(dim=-2)
            if self.wall_force is not None:
                force = force + self.wall_force(position, wall_segments, wall_mask)
            velocity = velocity + alpha * (speed * direction - velocity + tau * force)
            position = position + self.dt * velocity
            positions.append(position)
            if return_interactions:
                interaction_masks.append(active)
        trajectory = torch.stack(positions, dim=-2)
        if times is not None:
            times = torch.as_tensor(times, device=obs.device, dtype=obs.dtype).atleast_1d()
            horizon = self.frames * self.dt
            if times.ndim != 1 or not torch.isfinite(times).all() or ((times < 0) | (times > horizon)).any():
                raise ValueError("DPSF times must be within the prediction horizon")
            path = torch.cat([torch.zeros_like(trajectory[..., :1, :]), trajectory], dim=-2)
            index = (times / self.dt).clamp(0, self.frames)
            left = index.long().clamp_max(self.frames - 1)
            trajectory = torch.lerp(path[..., left, :], path[..., left + 1, :], (index - left)[:, None])
        if return_interactions:
            return trajectory, {"strength": strength, "active": torch.stack(interaction_masks, dim=-1)}
        return trajectory

    @torch.no_grad()
    def fit_targets(self, obs, future, neighbor_obs=None, neighbor_mask=None, *, return_mask=False,
                    wall_segments=None, wall_mask=None):
        """Fit effective coefficients, masking unobserved pair-time values.

        Neighbor paths use observation-only extrapolation. A small zero-centered
        ridge term selects an effective solution for underdetermined active pairs.
        Inactive pairs receive no coefficient supervision or normalization weight.
        """
        batch = obs.shape[0]
        goal = future[:, -1:, :]
        position = torch.cat([torch.zeros_like(goal), future[:, :-1]], dim=1)
        next_velocity = (future - position) / self.dt
        velocity = torch.cat([self._initial_velocity(obs)[:, None], next_velocity[:, :-1]], dim=1)
        direction = self._goal_direction(position, goal)
        last, neighbor_velocity, valid = self._neighbors(obs, neighbor_obs, neighbor_mask)
        times = torch.arange(self.frames, device=obs.device, dtype=obs.dtype) * self.dt
        neighbors = last[:, None] + times[None, :, None, None] * neighbor_velocity[:, None]
        pair_force, active = self._pair_forces(
            position, velocity, direction, neighbors, neighbor_velocity[:, None], valid[:, None],
        )

        candidates = obs.new_tensor([0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 1.9])
        tau = candidates[None, :, None, None]
        alpha = -torch.expm1(-self.dt / tau)
        drive = alpha * direction[:, None]
        social = (alpha * tau)[..., None] * pair_force[:, None]
        target = next_velocity[:, None] - (1.0 - alpha) * velocity[:, None]
        if self.wall_force is not None:
            environment_force = self.wall_force(position, wall_segments, wall_mask)
            target = target - alpha * tau * environment_force[:, None]
        drive_energy = drive.square().sum(dim=(-1, -2)).clamp_min(1e-6)
        ridge = 1e-6
        lipschitz = social.square().sum(dim=(-1, -2)).clamp_min(1e-8) + ridge
        strength = social.new_zeros(*social.shape[:-1])
        for _ in range(16):
            social_motion = (social * strength[..., None]).sum(dim=-2)
            speed = ((drive * (target - social_motion)).sum(dim=(-1, -2)) / drive_energy).clamp(0, 4)
            residual = drive * speed[..., None, None] + social_motion - target
            gradient = (social * residual.unsqueeze(-2)).sum(dim=-1) + ridge * strength
            strength = (strength - gradient / lipschitz[..., None]).clamp(0, 8)
        social_motion = (social * strength[..., None]).sum(dim=-2)
        speed = ((drive * (target - social_motion)).sum(dim=(-1, -2)) / drive_energy).clamp(0, 4)
        residual = drive * speed[..., None, None] + social_motion - target
        cost = residual.square().sum(dim=(-1, -2)) + ridge * strength.square().sum(dim=(-1, -2))
        cost = cost + 0.05 * (candidates - 0.5).square()
        best = cost.argmin(dim=1)
        rows = torch.arange(batch, device=obs.device)
        speed = speed[rows, best, None] / 4.0
        tau = (candidates[best, None] - 0.2) / 1.8
        strength = strength[rows, best].transpose(-1, -2) / 8.0
        pair_mask = active.transpose(-1, -2)
        if self.legacy:
            count = pair_mask.sum(dim=(-1, -2)).clamp_min(1)
            strength = ((strength * pair_mask).sum(dim=(-1, -2)) / count)[:, None]
            strength_mask = pair_mask.flatten(1).any(dim=1, keepdim=True)
        else:
            strength = strength.flatten(1)
            strength_mask = pair_mask.flatten(1)
        scalar = torch.cat([
            goal[:, 0] / self.goal_scale,
            torch.logit(torch.cat([speed, tau], dim=-1), eps=1e-3),
        ], dim=-1)
        values = torch.cat([scalar, torch.logit(strength, eps=1e-3)], dim=-1)
        mask = torch.cat([
            torch.ones(batch, self.scalar_count, dtype=torch.bool, device=obs.device),
            strength_mask,
        ], dim=-1)
        values = values.masked_fill(~mask, 0.0)
        return (values, mask) if return_mask else values
