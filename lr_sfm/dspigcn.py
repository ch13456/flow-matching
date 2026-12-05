"""DSPIGCN-style polynomial kinematics for the LR-SFM function prior.

The implementation follows the paper's physics-informed kinematic module:

    P(t) = sum_{k=0}^m a_k t^k
    L_p = ||P(t) - mu_0||_2^2 + ||dP(t)/dt - u_0||_2^2

where ``mu_0`` and ``u_0`` are produced by separate displacement and velocity
branches.  A four-layer convolutional PINN fuses those branch predictions and
outputs the polynomial coefficients.  The polynomial is used only as the flow
matching source, so the downstream LR-SFM residual remains free to model
turning, stopping, and interaction events.  This is a soft physical constraint,
not a unicycle/control integration layer.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .prior import FunctionPrior, HistoryDenoiser


def _four_layer_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float = 0.0,
) -> nn.Sequential:
    """Four-layer MLP used by the displacement/velocity decoders."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


def polynomial_derivative(
    coefficients: torch.Tensor,
    time: torch.Tensor,
    order: int = 0,
) -> torch.Tensor:
    """Evaluate a polynomial or one of its time derivatives.

    Args:
        coefficients: ``[..., C, m + 1, 2]`` ordered from ``a_0`` to ``a_m``.
        time: ``[T]`` frame times or physical sample times.
        order: derivative order. ``0`` evaluates ``P(t)``, ``1`` velocity, and
        ``2`` acceleration.

    Returns:
        Tensor with shape ``[..., C, T, 2]``.
    """
    if order < 0:
        raise ValueError("order must be non-negative")
    degree = coefficients.shape[-2] - 1
    if order > degree:
        return coefficients.new_zeros(
            *coefficients.shape[:-2], time.numel(), 2
        )
    value = coefficients.new_zeros(
        *coefficients.shape[:-2], time.numel(), 2
    )
    for power in range(order, degree + 1):
        factor = math.factorial(power) / math.factorial(power - order)
        value = value + (
            factor
            * time.pow(power - order).view(
                *([1] * (value.dim() - 2)), -1, 1
            )
            * coefficients[..., power, :].unsqueeze(-2)
        )
    return value


class SpatioTemporalGraphStream(nn.Module):
    """One DSPIGCN branch: social graph convolution + temporal dynamics.

    Each branch receives its own node features (displacement or velocity), but
    graph edges are built from pedestrian positions as in the paper.  Invalid
    neighbours are ignored independently at each timestep.
    """

    def __init__(
        self,
        *,
        feature_dim: int = 2,
        d_model: int = 64,
        nhead: int = 4,
        dropout: float = 0.1,
        max_frames: int = 32,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = d_model
        self.max_frames = max_frames
        self.ego_proj = nn.Linear(feature_dim, d_model)
        self.neighbor_proj = nn.Linear(feature_dim, d_model)
        self.temporal_position = nn.Parameter(
            torch.randn(1, max_frames, d_model) * 0.02
        )
        self.graph_conv = nn.Linear(d_model, d_model, bias=False)
        self.temporal_attn = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        # Both GCN and TCN are single-layer in the paper's implementation.
        self.temporal_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=3,
            dilation=2,
            padding=0,
        )
        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        ego_features: torch.Tensor,
        ego_positions: torch.Tensor,
        neighbor_features: torch.Tensor | None = None,
        neighbor_positions: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ego temporal tokens ``[B, T, d_model]``."""
        batch, frames = ego_features.shape[:2]
        if frames > self.max_frames:
            raise ValueError(
                f"observed frames {frames} exceed max_frames={self.max_frames}"
            )
        ego = self.ego_proj(ego_features)

        neighbor_count = 0
        if (
            neighbor_features is not None
            and neighbor_positions is not None
            and neighbor_features.shape[1] > 0
        ):
            neighbor_count = neighbor_features.shape[1]
            if neighbor_mask is None:
                valid = neighbor_features.new_ones(
                    batch, neighbor_count, frames, dtype=torch.bool
                )
            else:
                valid = neighbor_mask.bool()
                if valid.dim() == 2:
                    valid = valid[:, :, None].expand(
                        -1, -1, frames
                    )
                valid = valid[:, :, :frames]
            neighbor = self.neighbor_proj(neighbor_features)
            neighbor = neighbor * valid.unsqueeze(-1).to(neighbor.dtype)
            nodes = torch.cat([ego[:, None], neighbor], dim=1)       # [B,V,T,D]
            positions = torch.cat(
                [
                    ego_positions[:, None],
                    neighbor_positions[:, :neighbor_count, :frames],
                ],
                dim=1,
            )
            valid_nodes = torch.cat(
                [
                    ego_features.new_ones(batch, 1, frames, dtype=torch.bool),
                    valid,
                ],
                dim=1,
            )
        else:
            nodes = ego[:, None]
            positions = ego_positions[:, None]
            valid_nodes = ego_features.new_ones(
                batch, 1, frames, dtype=torch.bool
            )

        # [B,T,V,D] lets the dense graph convolution operate independently at
        # every timestep. Edge weight 1 / distance^2 follows Equation (1).
        nodes = nodes.permute(0, 2, 1, 3)
        positions = positions.permute(0, 2, 1, 3)
        valid_nodes = valid_nodes.permute(0, 2, 1)
        delta = positions.unsqueeze(3) - positions.unsqueeze(2)
        distance_sq = delta.square().sum(dim=-1)
        pair_valid = (
            valid_nodes.unsqueeze(-1) & valid_nodes.unsqueeze(-2)
        )
        edge = torch.where(
            pair_valid & (distance_sq > 1e-8),
            distance_sq.clamp_min(1e-8).reciprocal(),
            torch.zeros_like(distance_sq),
        )
        identity = torch.eye(
            edge.shape[-1], dtype=torch.bool, device=edge.device
        )
        edge = edge + identity.to(edge.dtype)
        edge = edge / edge.sum(dim=-1, keepdim=True).clamp_min(1.0)
        propagated = torch.einsum("btij,btjd->btid", edge, nodes)
        nodes = F.silu(nodes + self.graph_conv(propagated))

        ego_tokens = nodes[:, :, 0, :]
        ego_tokens = self.temporal_attn(
            ego_tokens + self.temporal_position[:, :frames]
        )

        # Causal dilated TCN with a residual connection.
        tcn_input = ego_tokens.transpose(1, 2)
        tcn_input = F.pad(tcn_input, (2, 0))
        tcn = self.temporal_conv(tcn_input).transpose(1, 2)
        return self.out_norm(ego_tokens + self.dropout(tcn))


class PolynomialPINN(nn.Module):
    """Fit DSPIGCN's motion equation and return its analytic derivatives."""

    def __init__(
        self,
        *,
        polynomial_order: int = 4,
        hidden_dim: int = 64,
        layers: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if polynomial_order < 1:
            raise ValueError("polynomial_order must be at least 1")
        if layers < 1:
            raise ValueError("pinn layers must be at least 1")
        self.polynomial_order = int(polynomial_order)
        convs: list[nn.Module] = []
        channels = 5  # mu_x, mu_y, u_x, u_y, dimensionless time
        for _ in range(layers):
            convs.extend(
                [
                    nn.Conv1d(channels, hidden_dim, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            channels = hidden_dim
        self.conv = nn.Sequential(*convs)
        self.coefficient_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * (self.polynomial_order + 1)),
        )
        # Start as an exact linear fit to the raw displacement branch. The
        # trainable residual then learns higher-order motion without making the
        # initial flow source random.
        nn.init.zeros_(self.coefficient_head[-1].weight)
        nn.init.zeros_(self.coefficient_head[-1].bias)

    def forward(
        self,
        displacement_mean: torch.Tensor,
        velocity_mean: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return polynomial position, derivatives, coefficients, and loss."""
        if displacement_mean.shape != velocity_mean.shape:
            raise ValueError("displacement and velocity predictions must match")
        if displacement_mean.dim() != 4 or displacement_mean.shape[-1] != 2:
            raise ValueError(
                "displacement_mean must be [B, K, T, 2]"
            )
        batch, modes, frames, _ = displacement_mean.shape
        frame_time = torch.arange(
            1,
            frames + 1,
            dtype=displacement_mean.dtype,
            device=displacement_mean.device,
        )
        normalized_time = (
            (frame_time - frame_time[0])
            / (frame_time[-1] - frame_time[0]).clamp_min(1.0)
        )
        t_expand = normalized_time.view(1, 1, frames, 1).expand(
            batch, modes, frames, 1
        )
        pinn_input = torch.cat(
            [
                displacement_mean,
                velocity_mean,
                t_expand,
            ],
            dim=-1,
        )                                                          # [B,K,T,5]
        encoded = self.conv(
            pinn_input.reshape(batch * modes, frames, 5).permute(0, 2, 1)
        ).permute(0, 2, 1)
        pooled = torch.cat(
            [encoded.mean(dim=1), encoded[:, -1]], dim=-1
        )
        residual_coefficients = self.coefficient_head(pooled).reshape(
            batch, modes, 2, self.polynomial_order + 1
        ).permute(0, 1, 3, 2)                                     # [B,K,m+1,2]

        # Linear base in the paper's ordinary polynomial basis:
        # a_0 + a_1 t. Higher-order coefficients start at zero.
        slope = (
            displacement_mean[:, :, -1] - displacement_mean[:, :, 0]
        ) / max(frames - 1, 1)
        base_coefficients = displacement_mean.new_zeros(
            batch, modes, self.polynomial_order + 1, 2
        )
        base_coefficients[:, :, 0] = (
            displacement_mean[:, :, 0] - slope
        )
        base_coefficients[:, :, 1] = slope
        coefficients = base_coefficients + residual_coefficients

        position = polynomial_derivative(
            coefficients, frame_time, order=0
        )
        velocity = polynomial_derivative(
            coefficients, frame_time, order=1
        )
        acceleration = polynomial_derivative(
            coefficients, frame_time, order=2
        )
        position_loss = F.mse_loss(position, displacement_mean)
        velocity_loss = F.mse_loss(velocity, velocity_mean)
        return {
            "position": position,
            "velocity": velocity,
            "acceleration": acceleration,
            "coefficients": coefficients,
            "coefficients_residual": residual_coefficients,
            "physics_loss": position_loss + velocity_loss,
            "position_loss": position_loss,
            "velocity_loss": velocity_loss,
        }


class DSPIGCNFunctionPrior(nn.Module):
    """History-conditioned DSPIGCN polynomial prior for LR-SFM flow matching."""

    def __init__(
        self,
        *,
        past_frames: int = 8,
        future_frames: int = 12,
        num_modes: int | None = 20,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        denoiser_max_delta: float = 0.15,
        polynomial_order: int = 4,
        pinn_hidden: int = 64,
        pinn_layers: int = 4,
    ) -> None:
        super().__init__()
        if num_modes is not None and num_modes < 1:
            raise ValueError("num_modes must be positive")
        self.past_frames = int(past_frames)
        self.future_frames = int(future_frames)
        self.num_modes = num_modes
        self.hidden_dim = int(hidden_dim)
        self.denoiser = HistoryDenoiser(
            past_frames=past_frames,
            max_delta=denoiser_max_delta,
        )
        self.denoiser_frozen = False
        self.register_buffer("length_scale", torch.tensor(1.0))
        self.displacement_stream = SpatioTemporalGraphStream(
            feature_dim=2,
            d_model=hidden_dim,
            nhead=4,
            dropout=dropout,
            max_frames=max(past_frames, 16),
        )
        self.velocity_stream = SpatioTemporalGraphStream(
            feature_dim=2,
            d_model=hidden_dim,
            nhead=4,
            dropout=dropout,
            max_frames=max(past_frames, 16),
        )
        mode_count = 1 if num_modes is None else num_modes
        self.mode_embedding = nn.Parameter(
            torch.randn(mode_count, hidden_dim) * 0.02
        )
        self.displacement_head = _four_layer_mlp(
            2 * hidden_dim + hidden_dim,
            hidden_dim,
            future_frames * 2,
            dropout=dropout,
        )
        self.velocity_head = _four_layer_mlp(
            2 * hidden_dim + hidden_dim,
            hidden_dim,
            future_frames * 2,
            dropout=dropout,
        )
        self.pinn = PolynomialPINN(
            polynomial_order=polynomial_order,
            hidden_dim=pinn_hidden,
            layers=pinn_layers,
            dropout=dropout,
        )

    @staticmethod
    def _neighbor_context(
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None,
        neighbor_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return FunctionPrior._neighbor_context(
            history, neighbor_obs, neighbor_mask
        )

    def masked_reconstruction(
        self,
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return FunctionPrior.masked_reconstruction(
            self,
            history,
            neighbor_obs=neighbor_obs,
            neighbor_mask=neighbor_mask,
            generator=generator,
        )

    def _prepare_neighbors(
        self,
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None,
        neighbor_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if neighbor_obs is None or neighbor_obs.shape[1] == 0:
            return None, None
        if neighbor_obs.shape[0] != history.shape[0]:
            return None, None
        neighbor_obs = neighbor_obs[:, :, : history.shape[1], :2]
        if neighbor_mask is None:
            mask = history.new_ones(
                neighbor_obs.shape[:3], dtype=torch.bool
            )
        else:
            mask = neighbor_mask.bool()
            if mask.dim() == 2:
                mask = mask[:, :, None].expand(
                    -1, -1, history.shape[1]
                )
            mask = mask[:, :, : history.shape[1]]
        return neighbor_obs, mask

    def _decode_modes(
        self,
        tokens: torch.Tensor,
        head: nn.Module,
        mode_count: int,
    ) -> torch.Tensor:
        batch = tokens.shape[0]
        history_context = torch.cat(
            [tokens.mean(dim=1), tokens[:, -1]], dim=-1
        )
        mode_tokens = self.mode_embedding[:mode_count].unsqueeze(0).expand(
            batch, -1, -1
        )
        repeated = history_context[:, None].expand(
            batch, mode_count, -1
        )
        decoded = head(torch.cat([repeated, mode_tokens], dim=-1))
        return decoded.reshape(
            batch, mode_count, self.future_frames, 2
        )

    def forward(
        self,
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        clean_history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if history.dim() != 3 or history.shape[-1] != 2:
            raise ValueError("history must be [B, T, 2]")
        context = self._neighbor_context(
            history, neighbor_obs, neighbor_mask
        )
        if clean_history is None:
            if self.denoiser_frozen:
                self.denoiser.eval()
            clean = self.denoiser(history, context)
        else:
            clean = clean_history
        velocity = torch.diff(
            clean, dim=1, prepend=clean[:, :1]
        )
        neighbors, valid = self._prepare_neighbors(
            clean, neighbor_obs, neighbor_mask
        )
        if neighbors is None:
            neighbor_velocity = None
        else:
            neighbor_velocity = torch.diff(
                neighbors, dim=2, prepend=neighbors[:, :, :1]
            )
        displacement_tokens = self.displacement_stream(
            clean,
            clean,
            neighbors,
            neighbors,
            valid,
        )
        velocity_tokens = self.velocity_stream(
            velocity,
            clean,
            neighbor_velocity,
            neighbors,
            valid,
        )
        mode_count = 1 if self.num_modes is None else self.num_modes
        displacement_mean = self._decode_modes(
            displacement_tokens, self.displacement_head, mode_count
        )
        velocity_mean = self._decode_modes(
            velocity_tokens, self.velocity_head, mode_count
        )
        pinn = self.pinn(displacement_mean, velocity_mean)
        trajectory = pinn["position"] * self.length_scale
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
            "physics_loss": pinn["physics_loss"],
            "kinematic_position_loss": pinn["position_loss"],
            "kinematic_velocity_loss": pinn["velocity_loss"],
            "kinematic_coefficients": pinn["coefficients"],
            "polynomial_velocity": pinn["velocity"],
            "polynomial_acceleration": pinn["acceleration"],
            "raw_displacement": displacement_mean,
            "raw_velocity": velocity_mean,
        }
        return trajectory, info

