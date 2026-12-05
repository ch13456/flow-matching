"""Cached vision-language scene features aligned to pedestrian coordinates."""

import torch
from torch import nn


def vlm_options_from_state(state):
    config = state.get("vlm_encoder.configuration")
    if config is None:
        return {"vlm_feature_dim": 0}
    return {
        "vlm_feature_dim": int(config.detach().cpu()[0]),
        "vlm_signature": state["vlm_encoder.signature"].detach().cpu(),
    }


def check_vlm_cache(data, options):
    bank = data.get("vlm_bank")
    if options["vlm_feature_dim"] == 0:
        if bank is not None:
            raise ValueError("This checkpoint has no VLM environment encoder")
        return
    if bank is None:
        raise ValueError("This checkpoint requires --vlm-features")
    if bank.feature_dim != options["vlm_feature_dim"] or not torch.equal(bank.signature, options["vlm_signature"]):
        raise ValueError("VLM cache model, prompts and grid settings must match the checkpoint")


class VLMFeatureBank:
    """Keep scene features once on CPU and gather them for each minibatch."""

    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("format_version") != 1:
            raise ValueError("Unsupported VLM feature cache format")
        self.signature = torch.as_tensor(saved["signature"], dtype=torch.uint8)
        if self.signature.shape != (32,):
            raise ValueError("VLM cache must contain a 32-byte encoder signature")
        self.feature_dim = int(saved["feature_dim"])
        self.names = list(saved["scenes"])
        if not self.names or self.feature_dim < 1:
            raise ValueError("VLM cache must contain scene features")
        self.lookup = {name: index for index, name in enumerate(self.names)}
        features, positions, masks, spatial = [], [], [], []
        for name in self.names:
            scene = saved["scenes"][name]
            tokens = scene["features"].float()
            points = scene["world_positions"].float()
            valid = scene["mask"].bool()
            local = scene["spatial"].bool()
            count = tokens.shape[0]
            if tokens.ndim != 2 or tokens.shape[1] != self.feature_dim:
                raise ValueError(f"VLM feature shape mismatch for {name}")
            if points.shape != (count, 2) or valid.shape != (count,) or local.shape != (count,):
                raise ValueError(f"VLM spatial metadata mismatch for {name}")
            if not torch.isfinite(tokens).all() or not torch.isfinite(points).all():
                raise ValueError(f"Non-finite VLM features or positions for {name}")
            if not valid.any():
                raise ValueError(f"VLM scene {name} has no valid image features")
            features.append(tokens)
            positions.append(points)
            masks.append(valid)
            spatial.append(local)
        self.features = torch.stack(features)
        self.positions = torch.stack(positions)
        self.mask = torch.stack(masks)
        self.spatial = torch.stack(spatial)

    def attach(self, data, split, subsets, last_position, rotation):
        missing = sorted(set(subsets) - self.lookup.keys())
        if missing:
            raise ValueError(f"VLM features missing trajectory subsets: {', '.join(missing)}")
        data[f"{split}_vlm_ids"] = torch.tensor([self.lookup[name] for name in subsets], dtype=torch.long)
        data[f"{split}_vlm_origin"] = last_position[:, 0].detach().cpu().clone()
        data[f"{split}_vlm_rotation"] = rotation.detach().cpu()
        data["vlm_bank"] = self


def vlm_batch(data, split, indices, device):
    bank = data.get("vlm_bank")
    if bank is None:
        return None
    if isinstance(indices, torch.Tensor):
        indices = indices.detach().cpu()
    ids = data[f"{split}_vlm_ids"][indices]
    origin = data[f"{split}_vlm_origin"][indices].to(device)
    rotation = data[f"{split}_vlm_rotation"][indices].to(device)
    features = bank.features[ids].to(device)
    spatial = bank.spatial[ids].to(device)
    world_points = bank.positions[ids].to(device)
    relative = torch.einsum("bij,bpj->bpi", rotation, world_points - origin[:, None])
    relative = relative.masked_fill(~spatial.unsqueeze(-1), 0.0)
    return {
        "features": features,
        "positions": relative,
        "mask": bank.mask[ids].to(device),
        "spatial": spatial,
    }


class VLMEnvironmentEncoder(nn.Module):
    """Read scene tokens from history or from individual flow candidates."""

    def __init__(self, feature_dim, d_model, signature):
        super().__init__()
        signature = torch.as_tensor(signature, dtype=torch.uint8)
        if signature.shape != (32,):
            raise ValueError("VLM encoder requires the cache's 32-byte signature")
        self.register_buffer("configuration", torch.tensor([feature_dim], dtype=torch.long))
        self.register_buffer("signature", signature.clone())
        self.feature_projection = nn.Sequential(nn.Linear(feature_dim, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.position_projection = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.attention = nn.MultiheadAttention(d_model, 4 if d_model % 4 == 0 else 2, batch_first=True)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, history, environment, *, paths=None, path_weight=None):
        if environment is None:
            raise ValueError("This checkpoint requires spatial VLM scene features")
        features = environment["features"].to(history.dtype)
        positions = environment["positions"].to(history.dtype)
        spatial = environment["spatial"].unsqueeze(-1).to(history.dtype)
        distance = torch.log1p(positions.norm(dim=-1, keepdim=True))
        location = torch.cat([torch.tanh(positions / 10.0), distance, spatial], dim=-1)
        tokens = self.feature_projection(features) + self.position_projection(location)
        single_query = history.ndim == 2
        query = history[:, None] if single_query else history
        attention_mask = None
        padding_mask = ~environment["mask"]
        if paths is not None:
            # paths: [B,Q,T,2], positions: [B,P,2], all in the ego frame.
            # Soft proximity keeps distant context accessible and the global
            # image token unbiased. It is not a traversability or wall mask.
            offsets = paths.unsqueeze(-2) - positions[:, None, None]
            closest = offsets.square().sum(-1).clamp_min(1e-8).sqrt().amin(dim=2)
            bias = -torch.log1p(closest / 2.0)
            bias = bias * environment["spatial"][:, None].to(bias.dtype)
            if path_weight is not None:
                bias = bias * path_weight.to(bias).reshape(-1, 1, 1)
            bias = bias.masked_fill(padding_mask[:, None], float("-inf"))
            batch, queries, count = bias.shape
            heads = self.attention.num_heads
            attention_mask = bias[:, None].expand(-1, heads, -1, -1).reshape(
                batch * heads, queries, count,
            )
            padding_mask = None
        result, _ = self.attention(
            query, tokens, tokens, key_padding_mask=padding_mask,
            attn_mask=attention_mask, need_weights=False,
        )
        result = self.output_norm(result)
        return result[:, 0] if single_query else result
