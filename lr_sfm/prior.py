"""History denoising and function prior used by the flow-matching model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class HistoryDenoiser(nn.Module):
    """Interaction-aware residual denoiser over the eight observed points.

    Each frame token carries its own position and velocity plus a pooled
    summary of the neighbours observed at that frame. The network predicts a
    bounded residual for the eight points; the last point is fixed so the
    prediction still starts from the real observation.
    """

    def __init__(
        self,
        *,
        past_frames: int = 8,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 8,
        context_dim: int = 4,
        dropout: float = 0.1,
        max_delta: float = 0.15,
    ) -> None:
        super().__init__()
        self.max_delta = max_delta
        self.input_projection = nn.Linear(
            4 + context_dim + 1, hidden_dim
        )
        self.position = nn.Parameter(
            torch.randn(1, past_frames, hidden_dim) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output = nn.Linear(hidden_dim, past_frames * 2)
        nn.init.normal_(self.output.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        history: torch.Tensor,
        context: torch.Tensor | None = None,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        velocity = torch.diff(
            history, dim=1, prepend=history[:, :1]
        )
        if context is None:
            context = history.new_zeros(
                *history.shape[:2],
                self.input_projection.in_features - 5,
            )
        if frame_mask is None:
            frame_mask = history.new_ones(*history.shape[:2], 1)
        tokens = self.input_projection(
            torch.cat([history, velocity, context, frame_mask], dim=-1)
        ) + self.position
        encoded = self.encoder(tokens)
        residual = self.output(encoded[:, -1]).reshape(
            *history.shape[:2], 2
        )
        residual = residual - residual[:, -1:]
        residual = self.max_delta * residual / (1.0 + residual.abs())
        return history + residual


class FunctionPrior(nn.Module):
    """Fit the denoised history and extrapolate a twelve-frame base curve.

    The prior mirrors the family used for the function fit:

        base(t) = v * t + budget * (c0 * ramp(t) + sum_k c_k * sin(pi*t*k/11))

    where ``v`` comes from a weighted least-squares line over the eight
    history points and ``budget`` scales with the observed speed. The
    coefficients are predicted by a small network and are bounded.
    """

    def __init__(
        self,
        *,
        past_frames: int = 8,
        future_frames: int = 12,
        hidden_dim: int = 64,
        modes: int = 4,
        gain: float = 1.0,
        min_budget: float = 0.15,
        max_budget: float = 8.0,
        smoothness: float = 1e-3,
        denoiser_max_delta: float = 0.15,
    ) -> None:
        super().__init__()
        self.past_frames = past_frames
        self.future_frames = future_frames
        self.modes = modes
        self.gain = gain
        self.min_budget = min_budget
        self.max_budget = max_budget

        self.denoiser = HistoryDenoiser(
            past_frames=past_frames,
            max_delta=denoiser_max_delta,
        )
        self.denoiser_frozen = False

        past_time = torch.arange(
            -(past_frames - 1), 1, dtype=torch.float32
        )
        future_time = torch.arange(
            1, future_frames + 1, dtype=torch.float32
        )
        weights = torch.exp(past_time / 3.0)
        weight_sum = weights.sum()
        time_mean = (weights * past_time).sum() / weight_sum
        denom = (weights * (past_time - time_mean).square()).sum()
        # slope = sum_i w_i (t_i - t_mean) y_i / denom
        slope_matrix = (
            weights * (past_time - time_mean)
        ) / denom
        self.register_buffer("slope_matrix", slope_matrix)

        ramp = future_time / max(future_frames - 1, 1)
        basis = torch.stack(
            [ramp]
            + [
                torch.sin(
                    math.pi * future_time * (mode + 1)
                    / max(future_frames - 1, 1)
                )
                for mode in range(modes)
            ],
            dim=1,
        )
        self.register_buffer("basis", basis)
        self.register_buffer("future_time", future_time)
        self.register_buffer(
            "lin_penalty",
            torch.eye(1 + modes) * smoothness,
        )

        self.context = _mlp(
            4 * past_frames,
            hidden_dim,
            2 * (1 + modes),
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    @staticmethod
    def _neighbor_context(
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None,
        neighbor_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        zeros = history.new_zeros(*history.shape[:2], 4)
        if neighbor_obs is None or neighbor_mask is None:
            return zeros
        anchor = history[:, -1:]
        relative = neighbor_obs - anchor[:, None, :]
        mask = neighbor_mask[..., None]
        count = mask.sum(dim=1).clamp_min(1.0)
        mean_relative = (relative * mask).sum(dim=1) / count
        distance = relative.norm(dim=-1).masked_fill(
            ~neighbor_mask, 1e6
        )
        min_distance = distance.amin(dim=1).unsqueeze(-1)
        has_neighbor = neighbor_mask.any(dim=1).unsqueeze(-1)
        min_distance = torch.where(
            has_neighbor,
            min_distance,
            torch.zeros_like(min_distance),
        )
        valid_ratio = neighbor_mask.float().mean(dim=1).unsqueeze(-1)
        return torch.cat(
            [mean_relative, min_distance, valid_ratio], dim=-1
        )

    def forward(
        self,
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        clean_history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        context = self._neighbor_context(
            history, neighbor_obs, neighbor_mask
        )
        if clean_history is None:
            if self.denoiser_frozen:
                self.denoiser.eval()
            clean = self.denoiser(history, context)
        else:
            clean = clean_history
        slope = torch.einsum(
            "t,ntd->nd", self.slope_matrix, clean
        )
        velocity = torch.diff(
            clean, dim=1, prepend=clean[:, :1]
        )
        features = torch.cat(
            [clean.flatten(1), velocity.flatten(1)],
            dim=-1,
        )
        parameters = torch.tanh(self.context(features)).reshape(
            clean.shape[0], 1 + self.modes, 2
        )
        budget = (
            slope.norm(dim=-1) * self.future_frames * self.gain
        ).clamp(min=self.min_budget, max=self.max_budget)
        offset = torch.einsum(
            "tk,nkd->ntd", self.basis, parameters
        ) * budget[:, None, None]
        base = slope[:, None, :] * self.future_time[None, :, None]
        base = base + offset
        return base, {
            "coefficients": parameters,
            "budget": budget,
            "clean_history": clean,
            "slope": slope,
            "residual": history - clean,
        }

    def masked_reconstruction(
        self,
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Hold out one observed frame and reconstruct it from the others."""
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
        context = self._neighbor_context(
            masked, neighbor_obs, neighbor_mask
        )
        clean = self.denoiser(masked, context, frame_mask)
        return F.l1_loss(clean[rows, index], history[rows, index])


class MultiFunctionPrior(nn.Module):
    """Fit a family bank to the denoised history and form K prior functions.

    With ``num_modes=None`` the historical family-selection behaviour is kept.
    Otherwise the prior returns exactly ``num_modes`` distinct,
    history-conditioned function trajectories. The modes combine deterministic
    low-discrepancy length/turn/curvature offsets with a learned low-rank
    residual. Every function starts at the last observed point and its
    zero-mean initial velocity is anchored to the observed final velocity.
    """

    def __init__(
        self,
        *,
        past_frames: int = 8,
        future_frames: int = 12,
        ridge: float = 1e-2,
        denoiser_max_delta: float = 0.15,
        length_gains: tuple[float, ...] = (1.0,),
        num_modes: int | None = None,
        mode_hidden: int = 64,
        max_length_log: float = 0.18,
        max_turn_rad: float = math.pi / 7.0,
        max_bend: float = 0.22,
        max_velocity_log: float = 0.10,
        smooth_ridge: float = 0.05,
    ) -> None:
        super().__init__()
        self.past_frames = past_frames
        self.future_frames = future_frames
        self.num_modes = num_modes
        self.max_length_log = float(max_length_log)
        self.max_turn_rad = float(max_turn_rad)
        self.max_bend = float(max_bend)
        self.max_velocity_log = float(max_velocity_log)
        self.smooth_ridge = float(smooth_ridge)
        self.denoiser = HistoryDenoiser(
            past_frames=past_frames,
            max_delta=denoiser_max_delta,
        )
        self.denoiser_frozen = False
        past_time = torch.arange(
            -(past_frames - 1), 1, dtype=torch.float32
        )
        future_time = torch.arange(
            1, future_frames + 1, dtype=torch.float32
        )
        future_u = future_time / max(future_frames, 1)

        def quadratic(t):
            return t.square() / (1.0 + 0.25 * t.square())

        def damped_cubic(t):
            return t.pow(3) / (1.0 + 0.25 * t.abs().pow(3))

        def exp_sat(t, tau):
            return 1.0 - torch.exp(-t.abs() / tau)

        def log_basis(t):
            return torch.log1p(t.abs())

        def rational(t, scale):
            return t / (1.0 + t.abs() / scale)

        def sigmoid_basis(t):
            return torch.sigmoid(t - 3.0) - torch.sigmoid(
                torch.tensor(-3.0)
            )

        def power_basis(t, power):
            return torch.sign(t) * t.abs().pow(power)

        def damped_sine(t, omega, gamma):
            return torch.sin(omega * t) * torch.exp(-gamma * t.abs())

        def damped_cos(t, omega, gamma):
            return (1.0 - torch.cos(omega * t)) * torch.exp(
                -gamma * t.abs()
            )

        def logistic_basis(t):
            return torch.sigmoid(t) - 0.5

        self.families = [
            (past_time[:, None], future_time[:, None], 0.0),
        ]

        def add(fn, penalty=1.0):
            self.families.append(
                (
                    torch.stack([past_time, fn(past_time)], dim=1),
                    torch.stack([future_time, fn(future_time)], dim=1),
                    penalty,
                )
            )

        add(quadratic)
        add(damped_cubic, 2.0)
        add(lambda t: exp_sat(t, 2.0))
        add(lambda t: exp_sat(t, 6.0))
        add(log_basis)
        add(lambda t: rational(t, 1.0))
        add(lambda t: rational(t, 4.0))
        add(sigmoid_basis)
        add(lambda t: power_basis(t, 0.5))
        add(lambda t: power_basis(t, 1.5))
        add(lambda t: damped_sine(t, 0.7, 0.1))
        add(lambda t: damped_sine(t, 1.4, 0.05))
        add(lambda t: damped_cos(t, 0.8, 0.1))
        add(logistic_basis)

        self.num_base_families = len(self.families)
        # 长度缩放因子：同一基函数族派生出不同位移尺度的先验，覆盖“过冲/不足”
        self.length_gains = tuple(float(g) for g in length_gains)
        # 全局长度校准系数：训练脚本按训练集 GT/先验长度比设置（随 ckpt 保存）
        self.register_buffer("length_scale", torch.tensor(1.0))
        self.num_families = self.num_base_families * len(self.length_gains)
        self.scorer = _mlp(
            4 * past_frames + self.num_families + 4,
            64,
            self.num_families,
        )
        for index, (past_design, future_design, penalty) in enumerate(
            self.families
        ):
            count = past_design.shape[1]
            # Second-difference Gram is a discrete proxy for \int ||f''||^2.
            second_difference = torch.diff(
                past_design, n=2, dim=0,
            )
            smooth_gram = second_difference.T @ second_difference
            smooth_gram = smooth_gram / smooth_gram.diagonal().mean().clamp_min(
                1e-6
            )
            lhs = (
                past_design.T @ past_design
                + ridge * penalty * torch.eye(
                    count, dtype=past_design.dtype,
                )
                + ridge * self.smooth_ridge * smooth_gram
            )
            self.register_buffer(f"past_{index}", past_design)
            self.register_buffer(f"future_{index}", future_design)
            self.register_buffer(
                f"fit_{index}", torch.linalg.inv(lhs) @ past_design.T
            )

        if num_modes is not None:
            if num_modes < 1:
                raise ValueError("num_modes must be positive")
            # Low-discrepancy fixed offsets guarantee distinct initial modes.
            mode_index = torch.arange(num_modes, dtype=torch.float32)
            phase_length = torch.remainder(
                mode_index * 0.61803398875, 1.0,
            ) - 0.5
            phase_turn = torch.remainder(
                mode_index * 0.41421356237, 1.0,
            ) - 0.5
            phase_bend = torch.remainder(
                mode_index * 0.73205080757, 1.0,
            ) - 0.5
            phase_velocity = torch.remainder(
                mode_index * 0.56984029099, 1.0,
            ) - 0.5
            # Keep one conservative mode exactly on the best history-fit
            # family. All remaining modes provide low-discrepancy coverage.
            phase_length[0] = 0.0
            phase_turn[0] = 0.0
            phase_bend[0] = 0.0
            phase_velocity[0] = 0.0
            self.register_buffer(
                "mode_length_log",
                2.0 * self.max_length_log * phase_length,
            )
            self.register_buffer(
                "mode_turn",
                2.0 * self.max_turn_rad * phase_turn,
            )
            self.register_buffer(
                "mode_bend",
                2.0 * self.max_bend * phase_bend,
            )
            self.register_buffer(
                "mode_velocity_log",
                2.0 * self.max_velocity_log * phase_velocity,
            )
            self.register_buffer("future_u", future_u)
            residual_modes = torch.arange(
                1, 5, dtype=future_time.dtype,
            )
            # Vanishing value and derivative at both temporal endpoints.
            residual_basis = (
                torch.sin(math.pi * future_u[:, None] * residual_modes[None, :])
                * future_u[:, None]
                * (1.0 - future_u[:, None])
            )
            self.register_buffer("mode_residual_basis", residual_basis)
            mode_dim = 32
            self.mode_embedding = nn.Parameter(
                torch.randn(num_modes, mode_dim) * 0.02
            )
            self.mode_context = _mlp(
                4 * past_frames, mode_hidden, mode_hidden,
            )
            self.mode_control = nn.Sequential(
                nn.Linear(mode_hidden + mode_dim, mode_hidden),
                nn.SiLU(),
                nn.Linear(mode_hidden, 4),
            )
            self.mode_residual = nn.Sequential(
                nn.Linear(mode_hidden + mode_dim, mode_hidden),
                nn.SiLU(),
                nn.Linear(mode_hidden, residual_basis.shape[1] * 2),
            )
            nn.init.zeros_(self.mode_control[-1].weight)
            nn.init.zeros_(self.mode_control[-1].bias)
            nn.init.zeros_(self.mode_residual[-1].weight)
            nn.init.zeros_(self.mode_residual[-1].bias)

    @staticmethod
    def _neighbor_context(
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None,
        neighbor_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return FunctionPrior._neighbor_context(
            history, neighbor_obs, neighbor_mask
        )

    def forward(
        self,
        history: torch.Tensor,
        neighbor_obs: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
        clean_history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        context = self._neighbor_context(
            history, neighbor_obs, neighbor_mask
        )
        if clean_history is None:
            if self.denoiser_frozen:
                self.denoiser.eval()
            clean = self.denoiser(history, context)
        else:
            clean = clean_history

        priors = []
        residuals = []
        for index in range(len(self.families)):
            coefficients = torch.einsum(
                "kt,ntd->nkd",
                getattr(self, f"fit_{index}"),
                clean,
            )
            prior = torch.einsum(
                "tk,nkd->ntd",
                getattr(self, f"future_{index}"),
                coefficients,
            )
            priors.append(prior)
            history_fit = torch.einsum(
                "tk,nkd->ntd",
                getattr(self, f"past_{index}"),
                coefficients,
            )
            residuals.append(
                (history_fit - clean).abs().mean(dim=(1, 2))
            )
        stacked = torch.stack(priors, dim=1)
        fit_residual = torch.stack(residuals, dim=1)
        gains = torch.tensor(
            self.length_gains, dtype=stacked.dtype, device=stacked.device,
        )
        if gains.numel() > 1 or float(gains[0]) != 1.0:
            # [B,F,T,2] -> [B,G,F,T,2] -> [B,G*F,T,2]，缩放整条轨迹长度
            stacked = (
                stacked[:, None] * gains[None, :, None, None, None]
            ).reshape(
                stacked.shape[0], -1, stacked.shape[-2], stacked.shape[-1],
            )
            fit_residual = (
                fit_residual[:, None]
                .expand(-1, gains.numel(), -1)
                .reshape(fit_residual.shape[0], -1)
            )
        if float(self.length_scale) != 1.0:
            stacked = stacked * self.length_scale
        velocity = torch.diff(
            clean, dim=1, prepend=clean[:, :1]
        )

        if self.num_modes is not None:
            batch = clean.shape[0]
            family_count = stacked.shape[1]
            # Rank all function families by their history fit, then cycle the
            # ranking so every mode receives a family while fixed geometric
            # offsets keep the K initial functions distinct.
            family_order = fit_residual.argsort(dim=1)
            family_ids = family_order[
                :, torch.arange(self.num_modes, device=clean.device)
                % family_count
            ]
            gather = family_ids[..., None, None].expand(
                batch, self.num_modes, stacked.shape[-2], stacked.shape[-1],
            )
            selected = stacked.gather(1, gather)

            history_features = torch.cat(
                [clean.flatten(1), velocity.flatten(1)], dim=-1,
            )
            z_hist = self.mode_context(history_features)
            z_modes = self.mode_embedding.unsqueeze(0).expand(batch, -1, -1)
            z_pair = torch.cat(
                [z_hist.unsqueeze(1).expand_as(z_modes), z_modes], dim=-1,
            )
            control = torch.tanh(self.mode_control(z_pair))
            log_length = (
                self.mode_length_log.unsqueeze(0)
                + self.max_length_log * control[..., 0]
            )
            turn = (
                self.mode_turn.unsqueeze(0)
                + self.max_turn_rad * control[..., 1]
            )
            bend = (
                self.mode_bend.unsqueeze(0)
                + self.max_bend * control[..., 2]
            )

            selected = selected * log_length.exp()[..., None, None]
            cos_t = torch.cos(turn)[..., None, None]
            sin_t = torch.sin(turn)[..., None, None]
            x, y = selected[..., 0], selected[..., 1]
            selected = torch.stack(
                [cos_t.squeeze(-1) * x - sin_t.squeeze(-1) * y,
                 sin_t.squeeze(-1) * x + cos_t.squeeze(-1) * y],
                dim=-1,
            )

            endpoint = selected[:, :, -1, :]
            direction = endpoint / endpoint.norm(dim=-1, keepdim=True).clamp_min(
                1e-5
            )
            normal = torch.stack(
                [-direction[..., 1], direction[..., 0]], dim=-1,
            )
            speed = velocity[:, -1, :].norm(dim=-1, keepdim=True)
            bend_scale = (speed * self.future_frames).clamp(0.1, 2.0)
            bend_curve = (
                torch.sin(math.pi * self.future_u)[None, None, :, None]
                * bend[..., None, None]
                * bend_scale[:, None, None, None]
                * normal[:, :, None, :]
            )
            selected = selected + bend_curve

            residual_raw = torch.tanh(
                self.mode_residual(z_pair)
            ).reshape(
                batch, self.num_modes,
                self.mode_residual_basis.shape[1], 2,
            )
            residual = torch.einsum(
                "tr,bkrd->bktd",
                self.mode_residual_basis,
                residual_raw,
            )
            residual = residual * bend_scale[:, None, None, None]
            selected = selected + residual

            # Match the observed final velocity. Mode-specific offsets are
            # bounded and have exactly zero batch-wise mean, so the multimodal
            # prior remains centred on the physical velocity continuity value.
            velocity_scale = (
                velocity[:, -1, :].norm(dim=-1, keepdim=True).clamp_min(0.05)
            )
            velocity_offset = (
                (
                    self.mode_velocity_log.unsqueeze(0)
                    + control[..., 3] * self.max_velocity_log
                )[..., None]
                * velocity_scale[:, None, :]
            )
            velocity_offset = (
                velocity_offset - velocity_offset.mean(dim=1, keepdim=True)
            )
            target_v = velocity[:, -1, :].unsqueeze(1) + velocity_offset
            current_v = selected[:, :, 0, :]
            velocity_delta = target_v - current_v
            t_future = self.future_u * self.future_frames
            t_span = max(self.future_frames * (self.future_frames - 1), 1)
            # Cubic correction with y(0)=0, y'(0)=1, y(1)=1 and y(T)=0.
            corr_shape = (
                t_future
                + t_future.square() * (1.0 - t_future) / t_span
            )
            selected = selected + (
                velocity_delta[..., None, :]
                * corr_shape[None, None, :, None]
            )
            initial_velocity_error = (
                selected[:, :, 0, :] - target_v
            ).norm(dim=-1).mean()
            function_smoothness = (
                selected[:, :, 2:]
                - 2.0 * selected[:, :, 1:-1]
                + selected[:, :, :-2]
            ).pow(2).mean()
            return selected, {
                "clean_history": clean,
                "residual": history - clean,
                "best_family": fit_residual.argmin(dim=1),
                "fit_residual": fit_residual,
                "scorer_logits": None,
                "mode_mixture": True,
                "family_ids": family_ids,
                "mode_control": control,
                "function_smoothness": function_smoothness,
                "initial_velocity": target_v,
                "initial_velocity_error": initial_velocity_error,
            }

        scorer_features = torch.cat(
            [
                clean.flatten(1),
                velocity.flatten(1),
                fit_residual,
                context.mean(dim=1),
            ],
            dim=-1,
        )
        return stacked, {
            "clean_history": clean,
            "residual": history - clean,
            "best_family": fit_residual.argmin(dim=1),
            "fit_residual": fit_residual,
            "scorer_logits": self.scorer(scorer_features),
        }
