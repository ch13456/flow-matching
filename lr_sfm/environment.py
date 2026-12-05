"""Wall geometry input, observation encoding and differentiable repulsion."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def wall_options_from_state(state):
    enabled = "dpsf_decoder.wall_force.log_strength" in state
    if not enabled:
        return {"wall_environment": False}
    return {
        "wall_environment": True,
        "wall_decay": float(state["dpsf_decoder.wall_force.decay"].detach().cpu()),
    }


def load_wall_geometry(path):
    """Read world-coordinate segments keyed by the exact trajectory subset name."""
    with Path(path).open(encoding="utf-8") as source:
        document = json.load(source)
    if not isinstance(document, dict) or not isinstance(document.get("scenes"), dict):
        raise ValueError("Wall JSON must contain a 'scenes' object keyed by subset names")
    geometry = {}
    for name, coordinates in document["scenes"].items():
        segments = torch.as_tensor(coordinates, dtype=torch.float32)
        if segments.numel() == 0:
            segments = segments.reshape(0, 2, 2)
        if segments.ndim != 3 or segments.shape[1:] != (2, 2):
            raise ValueError(f"Wall geometry for {name} must have shape [num_walls, 2, 2]")
        if not torch.isfinite(segments).all():
            raise ValueError(f"Wall geometry for {name} contains non-finite coordinates")
        if ((segments[:, 1] - segments[:, 0]).norm(dim=-1) < 1e-6).any():
            raise ValueError(f"Wall geometry for {name} contains a zero-length segment")
        geometry[name] = segments
    return geometry


def local_wall_geometry(geometry, subsets, last_position, rotation):
    """Select each sample's own scene before applying its history-only transform."""
    names = list(dict.fromkeys(subsets))
    missing = [name for name in names if name not in geometry]
    if missing:
        raise ValueError(f"Wall geometry is missing trajectory subsets: {', '.join(missing)}")
    capacity = max((geometry[name].shape[0] for name in names), default=0)
    walls = last_position.new_zeros(len(subsets), capacity, 2, 2)
    mask = torch.zeros(len(subsets), capacity, device=last_position.device, dtype=torch.bool)
    for name in names:
        index = torch.tensor([i for i, subset in enumerate(subsets) if subset == name], device=walls.device)
        segments = geometry[name].to(walls)
        count = segments.shape[0]
        relative = segments[None] - last_position[index, None]
        walls[index, :count] = torch.einsum("bij,blqj->blqi", rotation[index], relative)
        mask[index, :count] = True
    return walls, mask


def closest_wall_geometry(position, segments, mask=None):
    """Return closest points, outward directions, distances and valid segments."""
    if segments.ndim != 4 or segments.shape[0] != position.shape[0] or segments.shape[-2:] != (2, 2):
        raise ValueError("Wall segments must be [B, num_walls, 2, 2] in local coordinates")
    shape = (segments.shape[0],) + (1,) * (position.ndim - 2) + (segments.shape[1], 2)
    start = segments[:, :, 0].reshape(shape)
    edge = (segments[:, :, 1] - segments[:, :, 0]).reshape(shape)
    length_squared = edge.square().sum(dim=-1, keepdim=True)
    offset = position.unsqueeze(-2) - start
    fraction = ((offset * edge).sum(dim=-1, keepdim=True) / length_squared.clamp_min(1e-12)).clamp(0, 1)
    closest = start + fraction * edge
    displacement = position.unsqueeze(-2) - closest
    distance = displacement.norm(dim=-1, keepdim=True)
    normal = torch.stack([-edge[..., 1], edge[..., 0]], dim=-1) / length_squared.sqrt().clamp_min(1e-6)
    # At exact contact, choose the normal facing the last observed position.
    side = (-start * normal).sum(dim=-1, keepdim=True)
    normal = normal * torch.where(side >= 0, 1.0, -1.0)
    direction = torch.where(distance > 1e-6, displacement / distance.clamp_min(1e-6), normal)
    valid = length_squared.squeeze(-1) > 1e-12
    if mask is not None:
        valid = valid & mask.reshape(shape[:-1]).bool()
    return closest, direction, distance.squeeze(-1), valid


class WallRepulsion(nn.Module):
    """Shared positive environmental coefficient with exponential distance decay."""

    def __init__(self, decay=0.3):
        super().__init__()
        if not math.isfinite(decay) or decay <= 0:
            raise ValueError("Wall-force decay must be finite and positive")
        self.log_strength = nn.Parameter(torch.tensor(math.log(math.expm1(0.5))))
        self.register_buffer("decay", torch.tensor(float(decay)))

    def forward(self, position, segments, mask=None):
        if segments is None:
            raise ValueError("This checkpoint requires wall geometry during training and inference")
        _, direction, distance, valid = closest_wall_geometry(position, segments, mask)
        magnitude = F.softplus(self.log_strength) * torch.exp(-distance / self.decay)
        return (direction * (magnitude * valid).unsqueeze(-1)).sum(dim=-2)


class WallObsEncoder(nn.Module):
    """Encode a variable number of wall segments without depending on their order."""

    def __init__(self, d_model):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(6, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(self, obs, segments, mask=None):
        if segments is None:
            raise ValueError("Wall-conditioned Flow Matching requires wall geometry")
        origin = obs.new_zeros(obs.shape[0], 2)
        closest, direction, distance, valid = closest_wall_geometry(origin, segments, mask)
        length = (segments[:, :, 1] - segments[:, :, 0]).norm(dim=-1)
        features = torch.cat([
            closest, direction, torch.log1p(distance).unsqueeze(-1), torch.log1p(length).unsqueeze(-1),
        ], dim=-1)
        features = features.masked_fill(~valid.unsqueeze(-1), 0.0)
        embedded = self.embedding(features)
        weight = valid.to(embedded.dtype)
        return (embedded * weight.unsqueeze(-1)).sum(dim=1) / weight.sum(dim=1, keepdim=True).clamp_min(1)
