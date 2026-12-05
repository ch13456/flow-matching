"""LR-SFM: Low-Rank Spectral Flow Matching for Human Trajectory Prediction.

The model consists of a Social Transformer encoder, an MTR-style K/A self-attention
decoder, multi-query flow matching with WTA selection, and Spectral Diversity Loss
with per-mode learnable margins.
"""
import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import (
    SocialObsEncoder,
    TrajectoryObsEncoder,
)
from .decoder import MTRDecoderBlock
from .dct import (
    complete_dct_high_modes,
    dct_1d,
    dct_basis_matrix,
    idct_1d,
    orthogonalize,
)
from .basis import bspline_decode, bspline_encode
from .dspigcn import DSPIGCNFunctionPrior
from .dpsf import DPSFFunctionDecoder
from .environment import WallObsEncoder
from .vlm import VLMEnvironmentEncoder
from .gait import GaitBiomechanicsPrior
from .implicit import FUNCTION_SPACES, ImplicitTrajectoryDecoder
from .sfm import GeneratedSFMFunction, SFMFunctionDecoder
from .kinematic import KinematicFunctionAutoencoder, GeneratedKinematicFunction
from .prior import FunctionPrior, MultiFunctionPrior


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for the FM time step."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -freq)
        emb = t[:, None] * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class LRSFM(nn.Module):
    """Low-Rank Spectral Flow Matching with Spectral Diversity Loss.

    Operates on truncated DCT coefficients (first ``L`` modes) and trains
    ``K`` queries jointly with Winner-Takes-All selection and per-mode
    learnable contrastive margins.
    """

    def __init__(
        self,
        ctr_init_margins,                       # list[float], length = L
        L: int = 4,
        K: int = 20,
        A: int = 1,
        d_model: int = 128,
        decoder_blocks: int = 2,
        decoder_nhead: int = 4,
        decoder_dropout: float = 0.1,
        enc_nhead: int = 4,
        enc_layers: int = 4,
        social_nhead: int = 4,
        social_layers: int = 2,
        logit_norm_mean: float = -0.5,
        logit_norm_std: float = 1.5,
        drop_logi_k: float = 20.0,
        drop_logi_m: float = 0.5,
        cls_weight: float = 1.0,
        loss_space: str = "coeff",
        loss_endpoint_weight: float = 0.5,
        loss_frame_weight_power: float = 0.0,
        obs_len: int = 8,
        obs_input_dim: int = 2,
        encoder_type: str = "social",
        use_scene: bool = False,
        scene_grid: int = 100,
        compat_decoder: bool = False,
        pred_len: int = 12,
        prior_weight: float = 0.1,
        denoise_null_weight: float = 0.05,
        reconstruction_weight: float = 0.5,
        clean_smooth_weight: float = 0.05,
        function_smooth_weight: float = 0.02,
        prior_noise: float = 0.1,
        curvature_gain: float = 1.0,
        curvature_min: float = 0.15,
        curvature_max: float = 8.0,
        denoiser_max_delta: float = 0.15,
        prior_mode: str = "noise",
        function_model: str = "gait",
        multi_prior: bool = True,
        function_mixture: bool = True,
        polynomial_order: int = 4,
        pinn_hidden: int = 64,
        pinn_layers: int = 4,
        gait_dt: float = 0.4,
        kinematic_weight: float = 0.1,
        scorer_weight: float = 0.2,
        prior_bias_weight: float = 0.0,
        repulsion_weight: float = 0.0,
        anchors: torch.Tensor | None = None,
        prior_length_gains: tuple[float, ...] = (1.0,),
        tail_weight: float = 0.0,
        learnable_anchor_scale: int = 0,
        learnable_anchors: int = 0,
        high_head: int = 0,
        high_weight: float = 0.3,
        high_curv_weight: float = 0.0,
        high_hidden: int = 64,
        high_mean=None,
        space: str = "dct",
        learned_basis: int = 0,
        social_fusion: int = 0,
        prior_neighbors: int = 1,
        anchor_speed_scale: int = 0,
        anchor_speed_ref: float = 0.45,
        anchor_func: int = 0,
        aux_head: int = 0,
        aux_weight: float = 0.1,
        aux_hidden: int = 128,
        function_knots: int = 8,
        function_hidden: int = 128,
        function_dt: float = 0.4,
        function_accel_parallel: float = 6.0,
        function_accel_lateral: float = 6.0,
        function_substeps: int = 2,
        function_latent_scale: float = 1.0,
        function_fm_weight: float = 0.1,
        function_reconstruction_weight: float = 1.0,
        function_latent_weight: float = 0.001,
        function_yaw_rate_max: float = 1.5,
        function_residual_knots: int = 0,
        function_residual_scale: float = 0.35,
        function_control_version: int = 1,
        sfm_knots: int = 4,
        sfm_tau: float = 0.5,
        intent_modes: int = 0,
        intent_loss_weight: float = 0.1,
        dpsf_max_neighbors: int | None = 15,
        wall_environment: bool = False,
        wall_decay: float = 0.3,
        vlm_feature_dim: int = 0,
        vlm_signature=None,
    ):
        super().__init__()
        if space not in ("dct", "coord", "spline", *FUNCTION_SPACES):
            raise ValueError(f"Unknown space: {space}")
        self.space = space
        self.vlm_feature_dim = int(vlm_feature_dim)
        if self.vlm_feature_dim < 0 or (self.vlm_feature_dim and space not in ("sfm_function", "dpsf_function")):
            raise ValueError("Spatial VLM conditioning requires sfm_function or dpsf_function and a positive feature dimension")
        if self.vlm_feature_dim:
            self.vlm_encoder = VLMEnvironmentEncoder(self.vlm_feature_dim, d_model, vlm_signature)
            if space == "sfm_function":
                # Start with the unchanged SFM motion context; learn scene influence.
                self.sfm_vlm_gate = nn.Parameter(torch.zeros(()))
        self.wall_environment = bool(wall_environment)
        if self.wall_environment and space != "dpsf_function":
            raise ValueError("Wall forces require --space dpsf_function")
        if self.wall_environment:
            self.wall_encoder = WallObsEncoder(d_model)
        if space in ("sfm_function", "dpsf_function"):
            if A != 1 or obs_len < 2 or prior_mode != "noise":
                raise ValueError(f"{space} requires A=1, at least two observations and Gaussian noise")
            if anchors is not None or learned_basis or high_head:
                raise ValueError(f"{space} does not use anchors or DCT decoding extras")
            if function_fm_weight < 0:
                raise ValueError("SFM function flow weight must be non-negative")
            loss_space = "trajectory"
            self.function_fm_weight = float(function_fm_weight)
            if not 1 <= L <= pred_len:
                raise ValueError("SFM spectral diversity modes must be within the future horizon")
            if space == "sfm_function":
                self.sfm_decoder = SFMFunctionDecoder(pred_len, sfm_knots, function_dt, sfm_tau)
            else:
                self.dpsf_decoder = DPSFFunctionDecoder(
                    pred_len, function_dt, dpsf_max_neighbors, self.wall_environment, wall_decay,
                )
        if space == "implicit_function":
            if A != 1 or prior_mode != "noise" or anchors is not None or learned_basis or high_head:
                raise ValueError("implicit_function requires A=1, Gaussian noise and no DCT extras or anchors")
            if function_reconstruction_weight < 0:
                raise ValueError("Function reconstruction weight must be non-negative")
            L = pred_len
            self.implicit_decoder = ImplicitTrajectoryDecoder(pred_len, function_hidden, function_dt)
            self.function_reconstruction_weight = float(function_reconstruction_weight)
        if space == "kinematic_function":
            if A != 1 or prior_mode != "noise":
                raise ValueError("kinematic_function requires A=1 and prior_mode='noise'")
            if learned_basis or anchors is not None:
                raise ValueError("kinematic_function does not use a learned DCT basis or anchors")
            if min(function_fm_weight, function_reconstruction_weight, function_latent_weight) < 0:
                raise ValueError("Function loss weights must be non-negative")
            L = function_knots
            loss_space = "trajectory"
            self.function = KinematicFunctionAutoencoder(
                obs_len=obs_len, pred_len=pred_len,
                function_knots=function_knots, function_hidden=function_hidden,
                function_dt=function_dt,
                function_accel_parallel=function_accel_parallel,
                function_accel_lateral=function_accel_lateral,
                function_substeps=function_substeps,
                function_latent_scale=function_latent_scale,
                function_yaw_rate_max=function_yaw_rate_max,
                function_residual_knots=function_residual_knots,
                function_residual_scale=function_residual_scale,
                function_control_version=function_control_version,
            )
            self.function_fm_weight = float(function_fm_weight)
            self.function_reconstruction_weight = float(function_reconstruction_weight)
            self.function_latent_weight = float(function_latent_weight)
        self.social_fusion = bool(social_fusion)
        self.prior_neighbors = bool(prior_neighbors)
        # 按观测速度缩放锚点长度：只缩不放，ETH 等快速样本保持原锚点
        self.anchor_speed_scale = bool(anchor_speed_scale)
        self.anchor_speed_ref = float(anchor_speed_ref)
        # 0=关闭；1=正弦；2=过中点的二次曲线；3=常曲率圆弧；4=锚点与正弦各半
        self.anchor_func = int(anchor_func)
        if space == "coord":
            # 坐标空间建模：L 等于未来帧数，等价于“不做 DCT 截断”
            L = pred_len
        if L < 1:
            raise ValueError("L must be at least 1")
        if K < 1:
            raise ValueError("K must be at least 1")
        if A < 1:
            raise ValueError("A must be at least 1")
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for sinusoidal time embeddings")

        self.out_dim = 2 * (self.function.coefficient_count if space == "kinematic_function" else L)
        if space == "sfm_function":
            self.out_dim = 2 * self.sfm_decoder.knots
        elif space == "dpsf_function":
            self.out_dim = self.dpsf_decoder.parameter_count
        self.L = L
        self.K = K
        self.A = A
        self.d_model = d_model
        self.logit_norm_mean = logit_norm_mean
        self.logit_norm_std = logit_norm_std
        self.drop_logi_k = drop_logi_k
        self.drop_logi_m = drop_logi_m
        self.cls_weight = cls_weight
        if loss_space not in {"coeff", "trajectory"}:
            raise ValueError(f"Unknown loss_space: {loss_space}")
        self.loss_space = loss_space
        self.loss_endpoint_weight = float(loss_endpoint_weight)
        self.loss_frame_weight_power = float(loss_frame_weight_power)
        self.encoder_type = encoder_type
        self.compat_decoder = compat_decoder
        self.pred_len = pred_len
        self.intent_mode_count = int(intent_modes) if space == "sfm_function" else 0
        if self.intent_mode_count < 0:
            raise ValueError("intent_modes must be non-negative")
        self.intent_loss_weight = float(intent_loss_weight)
        if self.intent_loss_weight < 0:
            raise ValueError("intent_loss_weight must be non-negative")
        # 可学习正交时间基：默认关闭（固定 DCT），开启后用端到端训练的正交矩阵
        # 替代固定 DCT 矩阵；坐标空间下无意义，故仅在 DCT 空间生效。
        self.learned_basis = bool(learned_basis) and space == "dct"
        if self.learned_basis:
            self.basis_param = nn.Parameter(dct_basis_matrix(pred_len))
        self.prior_weight = prior_weight
        self.denoise_null_weight = denoise_null_weight
        self.reconstruction_weight = reconstruction_weight
        self.clean_smooth_weight = clean_smooth_weight
        self.function_smooth_weight = function_smooth_weight
        self.prior_noise = prior_noise
        self.multi_prior = multi_prior
        self.function_mixture = bool(function_mixture)
        if function_model not in {"gait", "dspigcn", "legacy"}:
            raise ValueError(f"Unknown function_model: {function_model}")
        self.function_model = function_model
        self.polynomial_order = int(polynomial_order)
        self.gait_dt = float(gait_dt)
        self.kinematic_weight = float(kinematic_weight)
        if space == "dpsf_function":
            self.social_fusion = True
            use_scene = False
        elif function_model == "gait" or space in FUNCTION_SPACES:
            # Both selected single-pedestrian modes are intentionally ego-only.
            self.social_fusion = False
            self.prior_neighbors = False
            social_fusion = 0
            prior_neighbors = 0
            use_scene = False
        self.scorer_weight = scorer_weight
        self.prior_bias_weight = prior_bias_weight
        self.repulsion_weight = repulsion_weight
        self.tail_weight = tail_weight
        if prior_mode not in {"function", "zero", "noise"}:
            raise ValueError(f"Unknown prior_mode: {prior_mode}")
        self.prior_mode = prior_mode
        # 锚点轨迹库：每个模式用一条真实数据聚类出的原型轨迹初始化流匹配起点
        self.use_anchors = anchors is not None and function_model != "gait"
        self.learnable_anchors = bool(learnable_anchors)
        self.learnable_anchor_scale = bool(learnable_anchor_scale)
        if self.use_anchors:
            anchors = torch.as_tensor(anchors, dtype=torch.float32)
            if anchors.dim() != 3 or anchors.shape[-1] != 2:
                raise ValueError("anchors must be [num_modes, future_frames, 2]")
            if anchors.shape[0] < K:
                raise ValueError("anchors must provide at least K modes")
            if anchors.shape[1] != pred_len:
                raise ValueError("anchors future length must equal pred_len")
            self.register_buffer(
                "anchor_future", anchors[:K].contiguous(), persistent=False,
            )
            if self.learnable_anchors:
                # 可学习锚点残差：初始为 0，等价于固定锚点
                self.anchor_delta = nn.Parameter(
                    torch.zeros_like(self.anchor_future)
                )
            if self.learnable_anchor_scale:
                # 每个锚点一个可学习长度缩放，exp(0)=1 表示初始不变
                self.anchor_log_scale = nn.Parameter(torch.zeros(K))
        if space in FUNCTION_SPACES:
            self.prior = None
        elif function_model == "gait":
            self.prior = GaitBiomechanicsPrior(
                past_frames=obs_len,
                future_frames=pred_len,
                num_modes=(
                    K if (multi_prior and self.function_mixture)
                    else None
                ),
                denoiser_max_delta=denoiser_max_delta,
                gait_dt=gait_dt,
            )
        elif function_model == "dspigcn":
            self.prior = DSPIGCNFunctionPrior(
                past_frames=obs_len,
                future_frames=pred_len,
                num_modes=(
                    K if (multi_prior and self.function_mixture)
                    else None
                ),
                hidden_dim=pinn_hidden,
                denoiser_max_delta=denoiser_max_delta,
                polynomial_order=polynomial_order,
                pinn_hidden=pinn_hidden,
                pinn_layers=pinn_layers,
            )
        elif multi_prior:
            self.prior = MultiFunctionPrior(
                past_frames=obs_len,
                future_frames=pred_len,
                denoiser_max_delta=denoiser_max_delta,
                length_gains=prior_length_gains,
                num_modes=(
                    K if (not self.use_anchors and self.function_mixture)
                    else None
                ),
            )
        else:
            self.prior = FunctionPrior(
                past_frames=obs_len,
                future_frames=pred_len,
                gain=curvature_gain,
                min_budget=curvature_min,
                max_budget=curvature_max,
                denoiser_max_delta=denoiser_max_delta,
            )

        # Encoder
        if encoder_type == "trajectory":
            self.enc = TrajectoryObsEncoder(
                obs_len=obs_len, input_dim=obs_input_dim, d_model=d_model,
                nhead=enc_nhead, num_layers=enc_layers, max_agents=A,
                use_scene_map=use_scene, scene_grid=scene_grid,
                nbr_input_dim=2 if self.social_fusion else 0,
            )
        elif encoder_type == "social":
            self.enc = SocialObsEncoder(
                obs_len=obs_len, input_dim=obs_input_dim, d_model=d_model,
                enc_nhead=enc_nhead, enc_layers=enc_layers,
                social_nhead=social_nhead, social_layers=social_layers,
            )
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        self.use_scene = use_scene

        # Query and agent positional embeddings
        self.motion_query_emb = nn.Embedding(K, d_model)
        self.agent_order_emb = nn.Embedding(A, d_model)
        if self.intent_mode_count:
            self.intent_mode_emb = nn.Embedding(self.intent_mode_count, d_model)
            self.intent_head = nn.Sequential(
                nn.Linear(d_model, d_model), nn.SiLU(),
                nn.Linear(d_model, self.intent_mode_count),
            )
            # Start with the previous candidate mixing behaviour disabled.
            self.mode_mix_gate = nn.Parameter(torch.zeros(()))

        # FM time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # Noisy DCT-coefficient embedding
        self.noisy_y_mlp = nn.Sequential(
            nn.Linear(self.out_dim, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # Pre-decoder self-attention on K and A axes
        noisy_nhead = 4 if compat_decoder else decoder_nhead
        noisy_norm_first = False if compat_decoder else True
        self.noisy_y_attn_k = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=noisy_nhead, dim_feedforward=d_model * 4,
            dropout=decoder_dropout, norm_first=noisy_norm_first, batch_first=True,
        )
        self.noisy_y_attn_a = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=noisy_nhead, dim_feedforward=d_model * 4,
            dropout=decoder_dropout, norm_first=noisy_norm_first, batch_first=True,
        )

        # Fuse [ctx, y_emb, t_emb] -> d_model
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.post_pe_mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # MTR decoder (K/A self-attention with AdaLN time modulation)
        self.decoder = MTRDecoderBlock(
            d_model, decoder_nhead, decoder_blocks, decoder_dropout,
            norm_first=not compat_decoder,
            compat_mode=compat_decoder,
            disable_k_attention=bool(self.intent_mode_count),
        )

        # Heads
        if compat_decoder:
            self.reg_head = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, d_model * 2), nn.ReLU(),
                nn.Linear(d_model * 2, self.out_dim),
            )
            self.cls_head = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, 1),
            )
        else:
            self.reg_head = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, self.out_dim),
            )
            self.cls_head = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, 1),
            )

        # 高模预测头：由低模 DCT 预测被截断的高频系数，替代训练集均值填充
        self.high_head = None
        self.high_weight = float(high_weight)
        self.high_curv_weight = float(high_curv_weight)
        high_modes = pred_len - L
        if space in ("coord", "spline", *FUNCTION_SPACES):
            high_modes = 0
        if high_head and high_modes > 0:
            if high_mean is None:
                high_mean = torch.zeros(high_modes, 2)
            self.register_buffer(
                "high_prior", torch.as_tensor(high_mean).float().reshape(high_modes, 2),
            )
            self.high_head = nn.Sequential(
                nn.Linear(self.out_dim, high_hidden), nn.SiLU(),
                nn.Linear(high_hidden, high_hidden), nn.SiLU(),
                nn.Linear(high_hidden, high_modes * 2),
            )
            # 零初始化：起点等价于“高模为 0”的平滑轨迹，再逐轮学出来
            nn.init.zeros_(self.high_head[-1].weight)
            nn.init.zeros_(self.high_head[-1].bias)

        # 辅助头：从条件表征直接预测终点位移与首末转角（sin/cos），
        # 把「走多远、转多少」显式写进表征，不改变候选生成方式。
        self.aux_head = None
        self.aux_weight = float(aux_weight)
        if aux_head and space != "dpsf_function":
            self.aux_head = nn.Sequential(
                nn.Linear(d_model, aux_hidden), nn.SiLU(),
                nn.Linear(aux_hidden, 4),
            )

        # Per-mode learnable margins (Spectral Diversity Loss)
        if len(ctr_init_margins) != L:
            if space in ("coord", "spline", *FUNCTION_SPACES):
                # 坐标空间下每个时间步都有 margin：把现有 margins 循环铺满
                ctr_init_margins = [
                    ctr_init_margins[i % len(ctr_init_margins)] for i in range(L)
                ]
            else:
                raise ValueError("ctr_init_margins must match L (DCT truncation order)")
        init_margins = torch.tensor(
            [max(float(m), 1e-4) for m in ctr_init_margins],
            dtype=torch.float32,
        )
        init_vals = []
        for m in init_margins.tolist():
            init_vals.append(math.log(math.exp(m) - 1.0) if m > 0.01 else -10.0)
        init_vals = torch.tensor(init_vals)
        self.mode_margin_logits = nn.Parameter(
            init_vals,
            requires_grad=True,
        )

    def _sdl_margins(self) -> torch.Tensor:
        return F.softplus(self.mode_margin_logits)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _encode(self, obs, neighbor_obs, neighbor_mask, scene_heatmap=None,
                wall_segments=None, wall_mask=None, vlm_environment=None):
        """Return ctx [B,D] for A=1, or [B,A,D] for A>1. Optionally fuses scene_ctx."""
        if self.space != "dpsf_function" and (self.function_model == "gait" or self.space in FUNCTION_SPACES):
            neighbor_obs = None
            neighbor_mask = None
            scene_heatmap = None
        if self.A > 1 and obs.dim() == 4:
            B = obs.shape[0]
            obs_flat = obs.reshape(B * self.A, *obs.shape[2:])
            nbr_flat = neighbor_obs.reshape(B * self.A, *neighbor_obs.shape[2:]) if neighbor_obs is not None else None
            mask_flat = neighbor_mask.reshape(B * self.A, *neighbor_mask.shape[2:]) if neighbor_mask is not None else None
            # social 分支的 cross-attention 需要按 agent 的 mask [B,M]，
            # 而 prior 仍使用逐帧 mask [B,M,T]；这里只在编码器入口做归并
            if mask_flat is not None and mask_flat.dim() == 3:
                mask_flat = mask_flat.any(dim=-1)
            ego_ctx = self.enc(obs_flat, nbr_flat, mask_flat).reshape(B, self.A, -1)
        else:
            enc_mask = neighbor_mask
            if enc_mask is not None and enc_mask.dim() == 3:
                enc_mask = enc_mask.any(dim=-1)
            if self.encoder_type == "social":
                ego_ctx = self.enc(obs, neighbor_obs, enc_mask)
            else:
                ego_ctx = self.enc(
                    obs, neighbor_obs, enc_mask, scene_heatmap=scene_heatmap
                )
        if self.wall_environment:
            ego_ctx = ego_ctx + self.wall_encoder(obs, wall_segments, wall_mask)
        if self.vlm_feature_dim and self.space != "sfm_function":
            ego_ctx = ego_ctx + self.vlm_encoder(ego_ctx, vlm_environment)
        return ego_ctx

    def _time_basis(self) -> torch.Tensor:
        """返回当前时间基矩阵 [T, T]（列正交）。仅在启用可学习基时调用。"""
        return orthogonalize(self.basis_param)

    def basis_encode(self, traj: torch.Tensor) -> torch.Tensor:
        """[..., T, 2] -> 系数 [..., T, 2]；未启用可学习基时退回固定 DCT。"""
        if self.space in FUNCTION_SPACES:
            raise ValueError("Function modes define their own training targets")
        if self.space == "spline":
            return bspline_encode(traj, self.L, fixed_origin=True)
        if not self.learned_basis:
            return dct_1d(traj)
        basis = self._time_basis().to(dtype=traj.dtype, device=traj.device)
        return torch.einsum("...td,tm->...md", traj, basis)

    def basis_decode(self, coeff: torch.Tensor) -> torch.Tensor:
        """[..., T, 2] 系数 -> 轨迹 [..., T, 2]；未启用可学习基时退回固定 iDCT。"""
        if self.space in FUNCTION_SPACES:
            raise ValueError("Function modes use model.decode_function")
        if self.space == "spline":
            coeff = coeff.clone()
            coeff[..., 0, :] = 0.0
            return bspline_decode(coeff, self.pred_len)
        if not self.learned_basis:
            return idct_1d(coeff)
        basis = self._time_basis().to(dtype=coeff.dtype, device=coeff.device)
        return torch.einsum("...md,tm->...td", coeff, basis)

    def compose_full_dct(
        self, low_dct, mean_high=None, linear_weight=None, full_frames=None,
    ) -> torch.Tensor:
        """把（已反归一化的）低模补全为完整 DCT。

        有高模头时用网络预测高频系数，否则退回训练集均值 + 线性插值。
        ``low_dct``: [..., L, 2]；返回 [..., T, 2]。
        """
        if self.space in {"coord", "spline"}:
            return low_dct
        if self.high_head is None:
            return complete_dct_high_modes(
                low_dct, mean_high=mean_high,
                linear_weight=linear_weight, full_frames=full_frames,
            )
        H = self.pred_len - self.L
        high = self.high_head(low_dct.flatten(-2)).reshape(
            *low_dct.shape[:-2], H, 2
        ) + self.high_prior.view(*([1] * (low_dct.dim() - 2)), H, 2)
        return torch.cat([low_dct, high], dim=-2)

    def decode_low_trajectory(self, low_coeff: torch.Tensor) -> torch.Tensor:
        """Decode retained coefficients to full frames for metric-aligned loss.

        This intentionally uses only the retained part of the representation;
        both prediction and target go through exactly the same decoder.
        """
        if self.space == "coord":
            return low_coeff
        if self.space == "spline":
            coeff = low_coeff.clone()
            coeff[..., 0, :] = 0.0
            return bspline_decode(coeff, self.pred_len)
        full = low_coeff.new_zeros(
            *low_coeff.shape[:-2], self.pred_len, 2,
        )
        full[..., : self.L, :] = low_coeff
        return self.basis_decode(full)

    def _anchor_bank(self, dtype=torch.float32) -> torch.Tensor:
        """返回当前的锚点轨迹库，支持可学习残差与每个锚点的长度缩放。"""
        bank = self.anchor_future.to(dtype)
        if self.learnable_anchors:
            bank = bank + self.anchor_delta.to(dtype)
        if self.learnable_anchor_scale:
            bank = bank * torch.exp(self.anchor_log_scale.to(dtype))[:, None, None]
        return bank

    def _coeff(self, traj: torch.Tensor) -> torch.Tensor:
        """[..., T, 2] -> 系数表示 [..., L, 2]；坐标空间下为恒等映射。"""
        if self.space == "coord":
            return traj
        if self.space == "spline":
            return bspline_encode(traj, self.L, fixed_origin=True)
        return self.basis_encode(traj)[..., : self.L, :]

    def _noise_source(self, reference, K, tied_noise=False):
        """Standard Gaussian source, independent across hypotheses by default."""
        batch = reference.shape[0]
        noise = torch.randn(
            batch, 1 if tied_noise else K, self.A, self.out_dim,
            device=reference.device, dtype=reference.dtype,
        )
        if tied_noise:
            noise = noise.expand(batch, K, self.A, self.out_dim).clone()
        return noise

    def _prior_dct(
        self, obs, dct_min, dct_max,
        neighbor_obs=None, neighbor_mask=None,
    ):
        """Return the normalised DCT of the function-prior trajectory."""
        if not self.prior_neighbors:
            # 保留编码器的社会输入，但先验仍按无邻居的方式生成 x0
            neighbor_obs, neighbor_mask = None, None
        if obs.shape[-1] >= 4:
            history = obs[..., 2:4]
        else:
            history = obs
        batch_shape = history.shape[:-2]
        flat = history.reshape(-1, history.shape[-2], 2)
        flat_neighbors = None
        flat_mask = None
        if neighbor_obs is not None and neighbor_mask is not None:
            flat_neighbors = neighbor_obs.reshape(
                -1, *neighbor_obs.shape[-3:]
            )
            flat_mask = neighbor_mask.reshape(
                -1, *neighbor_mask.shape[-2:]
            )
        if self.function_model == "gait":
            flat_neighbors, flat_mask = None, None
            context = flat.new_zeros(flat.shape[0], 4)
        else:
            context = self.prior._neighbor_context(
                flat, flat_neighbors, flat_mask
            )
        if self.prior.denoiser_frozen:
            self.prior.denoiser.eval()
        clean = self.prior.denoiser(flat, context)
        if self.use_anchors:
            # 锚点库模式：不做函数族拟合，直接用 K 条原型轨迹的 DCT 作为 x0
            anchor = self._anchor_bank(flat.dtype)                   # [K,T,2]
            anchor = anchor.unsqueeze(0).expand(flat.shape[0], *anchor.shape)
            if self.anchor_speed_scale and self.anchor_speed_ref > 0:
                # 观测速度（m/帧）相对参考速度缩放锚点未来，范围 [0.75, 1.0]
                step = flat[:, 1:] - flat[:, :-1]                    # [N,T-1,2]
                speed = step.norm(dim=-1).mean(dim=-1)               # [N]
                scale = (speed / self.anchor_speed_ref).clamp(0.75, 1.0)
                anchor = anchor * scale.view(-1, 1, 1, 1)
            if self.anchor_func:
                anchor = self._anchor_to_function(anchor, self.anchor_func)
            low = self._coeff(anchor)
            mn = dct_min[: self.L]
            mx = dct_max[: self.L]
            x0 = 2.0 * (low - mn) / (mx - mn).clamp_min(1e-6) - 1.0
            x0 = x0.reshape(*batch_shape, self.K, self.out_dim)
            base = anchor.reshape(*batch_shape, self.K, anchor.shape[-2], 2)
            info = {"clean_history": clean, "residual": flat - clean}
            if (
                self.prior.denoiser_frozen
                or not hasattr(self.prior, "masked_reconstruction")
            ):
                info["reconstruction"] = flat.new_zeros(())
            else:
                info["reconstruction"] = self.prior.masked_reconstruction(
                    flat, flat_neighbors, flat_mask,
                )
            prior_logits = None
        else:
            base, info = self.prior(
                flat,
                neighbor_obs=flat_neighbors,
                neighbor_mask=flat_mask,
                clean_history=clean,
            )
            if (
                self.prior.denoiser_frozen
                or not hasattr(self.prior, "masked_reconstruction")
            ):
                info["reconstruction"] = flat.new_zeros(())
            else:
                info["reconstruction"] = self.prior.masked_reconstruction(
                    flat, flat_neighbors, flat_mask,
                )
            low = self._coeff(base)
            mn = dct_min[: self.L]
            mx = dct_max[: self.L]
            x0 = 2.0 * (low - mn) / (mx - mn).clamp_min(1e-6) - 1.0
            if base.dim() == 4:
                x0 = x0.reshape(*batch_shape, base.shape[1], self.out_dim)
                base = base.reshape(
                    *batch_shape, base.shape[1], base.shape[2], 2
                )
            else:
                x0 = x0.reshape(*batch_shape, self.out_dim)
            prior_logits = info.get("scorer_logits")
            if prior_logits is not None:
                prior_logits = prior_logits.reshape(*batch_shape, -1)
        if self.prior_mode == "zero":
            x0 = torch.zeros_like(x0)
        elif self.prior_mode == "noise":
            x0 = torch.randn_like(x0)
        return (
            x0,
            base,
            info,
            clean.reshape(*batch_shape, clean.shape[-2], 2),
            prior_logits,
        )

    @staticmethod
    def _anchor_to_function(anchor: torch.Tensor, mode: int = 1) -> torch.Tensor:
        """由锚点参数化一条平滑函数轨迹，作为流匹配起点。

        - mode=1：终点位移 + 正弦横向弯曲（原方案）；
        - mode=2：二次曲线，严格穿过锚点中点与终点，保留更多形状；
        - mode=3：常曲率圆弧，按锚点形状拟合转角，适合转弯/短程；
        - mode=4：锚点与原正弦函数各占一半；
        - mode=5：斜坡 + 门控 + 谐波基的受限最小二乘；
        - mode=6：15 个函数族逐一拟合，每个锚点选择重构误差最小的族。

        mode=5/6 会强制函数终点与锚点终点一致。候选首先由 anchor bank
        分开，再按自身形状选择函数族，避免为了统一函数形式而压缩候选差异。

        输入/输出形状均为 ``[..., T, 2]``，起点固定在原点，终点与锚点一致。
        """
        T = anchor.shape[-2]
        t = torch.linspace(
            0.0, 1.0, T, device=anchor.device, dtype=anchor.dtype,
        )
        end = anchor[..., -1, :]
        dist = end.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        unit = end / dist
        normal = torch.stack([-unit[..., 1], unit[..., 0]], dim=-1)
        lead = (1,) * (anchor.dim() - 2)
        tt = t.view(*lead, T, 1)

        def _sine() -> torch.Tensor:
            proj = (anchor * normal.unsqueeze(-2)).sum(dim=-1)   # [...,T]
            sine = torch.sin(math.pi * t)
            amp = (proj * sine).sum(dim=-1) / sine.pow(2).sum().clamp_min(1e-6)
            amp = amp.clamp(-0.5, 0.5) * dist.squeeze(-1)
            ramp = tt * end.unsqueeze(-2)
            curve = (
                (amp.unsqueeze(-1) * sine).unsqueeze(-1) * normal.unsqueeze(-2)
            )
            return ramp + curve

        if mode == 1:
            return _sine()
        if mode == 2:
            mid = 0.5 * (
                anchor[..., (T - 1) // 2, :] + anchor[..., T // 2, :]
            )
            q = (8.0 * mid - end) / 6.0
            return (
                3.0 * (1.0 - tt) * tt * q.unsqueeze(-2)
                + tt.pow(3) * end.unsqueeze(-2)
            )
        if mode == 4:
            return 0.5 * (anchor + _sine())
        if mode == 3:
            flat = anchor.reshape(-1, T, 2)
            end_f = flat[:, -1, :]
            dist_f = end_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            phi = torch.atan2(end_f[:, 1], end_f[:, 0])
            cos_p, sin_p = torch.cos(phi), torch.sin(phi)
            grid = torch.linspace(
                -1.4, 1.4, 25, device=anchor.device, dtype=anchor.dtype,
            ).view(1, 1, -1)
            small = grid.abs() < 1e-3
            th = torch.where(small, torch.ones_like(grid), grid)
            rad = 1.0 / (2.0 * torch.sin(th / 2.0))
            u = th * (t.view(1, T, 1) - 0.5)
            xs = rad * (torch.sin(u) + torch.sin(th / 2.0))
            ys = rad * (torch.cos(u) - torch.cos(th / 2.0))
            straight_x = t.view(1, T, 1).expand_as(xs)
            xs = torch.where(small, straight_x, xs)
            ys = torch.where(small, torch.zeros_like(ys), ys)
            x_rot = xs * cos_p.view(-1, 1, 1) - ys * sin_p.view(-1, 1, 1)
            y_rot = xs * sin_p.view(-1, 1, 1) + ys * cos_p.view(-1, 1, 1)
            shape = torch.stack([x_rot, y_rot], dim=-1)
            shape = shape * dist_f.view(-1, 1, 1, 1)          # [N,T,G,2]
            err = ((shape - flat.unsqueeze(2)).pow(2)).mean(dim=(1, 3))
            idx = err.argmin(dim=-1)
            picked = shape[
                torch.arange(shape.shape[0], device=anchor.device), :, idx, :
            ]
            return picked.reshape_as(anchor)
        if mode == 5:
            flat = anchor.reshape(-1, T, 2)
            gate1 = torch.sigmoid((t - 0.3) / 0.1) - torch.sigmoid(
                torch.tensor(-3.0)
            )
            gate2 = torch.sigmoid((t - 0.6) / 0.1) - torch.sigmoid(
                torch.tensor(-6.0)
            )
            basis = torch.stack(
                [
                    t,
                    gate1,
                    gate2,
                    torch.sin(math.pi * t),
                    torch.sin(2.0 * math.pi * t),
                    torch.sin(3.0 * math.pi * t),
                ],
                dim=1,
            )
            penalty = torch.diag(
                torch.tensor(
                    [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                    device=anchor.device,
                    dtype=anchor.dtype,
                )
            )
            lhs = basis.T @ basis + 1e-3 * penalty
            fit = torch.linalg.inv(lhs) @ basis.T
            coefficients = torch.einsum("kt,ntd->nkd", fit, flat)
            gate1_end = 1.0 - torch.sigmoid(torch.tensor(-3.0))
            gate2_end = 1.0 - torch.sigmoid(torch.tensor(-6.0))
            coefficients[:, 0, :] = (
                flat[:, -1, :]
                - gate1_end * coefficients[:, 1, :]
                - gate2_end * coefficients[:, 2, :]
            )
            recon = torch.einsum("tk,nkd->ntd", basis, coefficients)
            return recon.reshape_as(anchor)
        if mode == 6:
            flat = anchor.reshape(-1, T, 2)
            ft = torch.arange(
                1, T + 1, dtype=anchor.dtype, device=anchor.device
            )

            def gate(t0, tau):
                return torch.sigmoid((ft - t0) / tau) - torch.sigmoid(
                    torch.tensor(-t0 / tau)
                )

            families = [
                [ft],
                [ft, ft.square() / (1.0 + 0.25 * ft.square())],
                [ft, ft.pow(3) / (1.0 + 0.25 * ft.abs().pow(3))],
                [ft, 1.0 - torch.exp(-ft.abs() / 2.0)],
                [ft, 1.0 - torch.exp(-ft.abs() / 6.0)],
                [ft, torch.log1p(ft.abs())],
                [ft, ft / (1.0 + ft.abs())],
                [ft, ft / (1.0 + ft.abs() / 4.0)],
                [ft, gate(3.0, 1.0)],
                [ft, torch.sign(ft) * ft.abs().pow(0.5)],
                [ft, torch.sign(ft) * ft.abs().pow(1.5)],
                [ft, torch.sin(0.7 * ft) * torch.exp(-0.1 * ft.abs())],
                [ft, torch.sin(1.4 * ft) * torch.exp(-0.05 * ft.abs())],
                [
                    ft,
                    (1.0 - torch.cos(0.8 * ft))
                    * torch.exp(-0.1 * ft.abs()),
                ],
                [ft, torch.sigmoid(ft) - 0.5],
            ]
            best = None
            best_error = None
            for columns in families:
                basis = torch.stack(columns, dim=1)
                count = basis.shape[1]
                penalty = 1e-3 * torch.eye(
                    count, device=anchor.device, dtype=anchor.dtype
                )
                penalty[0, 0] = 0.0
                lhs = basis.T @ basis + penalty
                fit = torch.linalg.inv(lhs) @ basis.T
                coefficients = torch.einsum(
                    "kt,ntd->nkd", fit, flat
                )
                # 保留锚点终点：固定线性的时间项，用剩余函数项补齐终点。
                # 这样函数族选择只影响中间形状，不会把候选终点重新揉到一起。
                coefficients[:, 0, :] = (
                    flat[:, -1, :]
                    - torch.einsum(
                        "k,nkd->nd", basis[-1, 1:], coefficients[:, 1:, :]
                    )
                ) / basis[-1, 0].clamp_min(1e-6)
                recon = torch.einsum(
                    "tk,nkd->ntd", basis, coefficients
                )
                error = (recon - flat).pow(2).mean(dim=(1, 2))
                if best is None:
                    best = recon
                    best_error = error
                else:
                    mask = error < best_error
                    best[mask] = recon[mask]
                    best_error[mask] = error[mask]
            return best.reshape_as(anchor)
        raise ValueError(f"Unknown anchor_func mode: {mode}")

    @staticmethod
    def _prior_index(logits, K, device, num_families):
        if logits is None:
            return torch.zeros(K, dtype=torch.long, device=device)
        flat = logits.reshape(-1, num_families)
        top_count = min(8, num_families)
        top = flat.topk(top_count, dim=-1).indices
        if K == 20 and top_count == 8:
            repeats = torch.tensor(
                [6, 2, 2, 2, 2, 2, 2, 2], device=device
            )
            index = torch.repeat_interleave(top, repeats, dim=1)
        else:
            index = top[:, torch.arange(K, device=device) % top_count]
        return index.reshape(*logits.shape[:-1], K)

    @staticmethod
    def _replace_history(obs, clean):
        """Use the denoised history inside the encoder input."""
        if obs.shape[-1] < 4:
            return clean
        output = obs.clone()
        output[..., 2:4] = clean
        if obs.shape[-1] >= 6:
            velocity = torch.diff(
                clean, dim=-2, prepend=clean[..., :1, :]
            )
            output[..., 4:6] = velocity
        return output

    def _run_network(self, y_t, t, ctx, training: bool, *, intent_ids=None,
                     vlm_obs=None, vlm_environment=None):
        """y_t: [B,K,A,out_dim], t: [B], ctx: [B,D] or [B,A,D] -> pred_x1, pred_cls."""
        B, K, A = y_t.shape[:3]
        dev = y_t.device

        y_emb = self.noisy_y_mlp(y_t)

        t_emb = self.time_mlp(t * 1000.0)
        t_batch = t_emb[:, None, None, :].expand(B, K, A, -1)

        k_pe = self.motion_query_emb(torch.arange(K, device=dev))[None, :, None, :].expand(B, K, A, -1)
        a_pe = self.agent_order_emb(torch.arange(A, device=dev))[None, None, :, :].expand(B, K, A, -1)

        # Keep SFM intent candidates distinct; generic query-index embeddings
        # otherwise make the same intent depend on arbitrary candidate order.
        mode_conditioned = self.intent_mode_count > 0 and intent_ids is not None
        y_emb = y_emb + a_pe
        if not mode_conditioned:
            y_emb = y_emb + k_pe
        mixed = self.noisy_y_attn_k(
            y_emb.permute(0, 2, 1, 3).reshape(B * A, K, -1)
        ).reshape(B, A, K, -1).permute(0, 2, 1, 3)
        if self.intent_mode_count:
            if intent_ids is None or intent_ids.shape != (B, K):
                raise ValueError("SFM intent-conditioned flow requires [B,K] intent ids")
            intent = self.intent_mode_emb(intent_ids).unsqueeze(2).expand(B, K, A, -1)
            # Do not let candidate attention erase the explicit mode identity.
            y_emb = y_emb + torch.tanh(self.mode_mix_gate) * (mixed - y_emb)
            y_emb = y_emb + intent
        else:
            y_emb = mixed
        y_emb = self.noisy_y_attn_a(
            y_emb.reshape(B * K, A, -1)
        ).reshape(B, K, A, -1)

        # Time-dependent embedding dropout (training only)
        if training:
            p_m = torch.sigmoid(self.drop_logi_k * (t - self.drop_logi_m))
            y_emb = y_emb.masked_fill(
                torch.rand(B, 1, 1, 1, device=dev) < p_m[:, None, None, None], 0.0,
            )

        if ctx.dim() == 2:
            ctx_batch = ctx[:, None, None, :].expand(B, K, A, -1)
        else:
            ctx_batch = ctx[:, None, :, :].expand(B, K, A, -1)
        if self.space == "sfm_function" and self.vlm_feature_dim:
            if vlm_obs is None:
                raise ValueError("SFM scene conditioning requires the observed history")
            # Read the scene for each current candidate, using only the flow state
            # available in both training and sampling. Early noisy paths get less
            # spatial influence. No separate ground-truth path is supplied to
            # the scene branch; training uses the usual interpolated flow state.
            paths = self.decode_function(vlm_obs, y_t).reshape(B, K * A, self.pred_len, 2)
            scene_query = (ctx_batch + y_emb + t_batch).reshape(B, K * A, -1)
            scene_ctx = self.vlm_encoder(
                scene_query, vlm_environment, paths=paths, path_weight=t,
            ).reshape(B, K, A, -1)
            ctx_batch = ctx_batch + self.sfm_vlm_gate.tanh() * scene_ctx
        fused = self.fusion_mlp(torch.cat([ctx_batch, y_emb, t_batch], dim=-1))
        query_position = a_pe if mode_conditioned else (k_pe + a_pe)
        query = self.post_pe_mlp(fused + query_position)
        readout = self.decoder(query, t_emb)

        return self.reg_head(readout), self.cls_head(readout).squeeze(-1)

    def _intent_logits(self, ctx):
        if not self.intent_mode_count:
            return None
        if ctx.dim() != 2:
            ctx = ctx.mean(dim=1)
        return self.intent_head(ctx)

    @torch.no_grad()
    def _sample_intent_ids(self, ctx, K):
        """Allocate candidates across predicted intent modes.

        Keep one candidate for each of the most likely modes before sampling
        the remaining slots, so K=20 does not accidentally miss a learned mode.
        """
        if not self.intent_mode_count:
            return None
        logits = self._intent_logits(ctx)
        B, modes = logits.shape
        guaranteed = min(K, modes)
        ids = logits.topk(guaranteed, dim=-1).indices
        if K > guaranteed:
            probs = logits.softmax(dim=-1)
            extra = torch.multinomial(probs, K - guaranteed, replacement=True)
            ids = torch.cat([ids, extra], dim=-1)
        return ids

    def _diversity_losses(
        self, pred_pm, winner, winner_metric, sdl_skip_best_m=0,
        sdl_skip_worst_m=0, sdl_std_pull_weight=0.0,
        sdl_std_pull_scale=1.0, sdl_mode_std=None,
    ):
        B, K, A, L = pred_pm.shape[:4]
        dev = pred_pm.device
        pred_x1 = pred_pm
        if K > 1:
            margins = self._sdl_margins()                             # [L]
            mode_weights = pred_x1.new_ones(L) / L

            winner_gather = winner[:, None, :, None, None].expand(B, 1, A, L, 2)
            center = pred_pm.gather(1, winner_gather).expand_as(pred_pm)
            dist_to_center = (pred_pm - center).norm(dim=-1)         # [B,K,A,L]

            hinge_per_mode = torch.clamp(margins - dist_to_center, min=0)
            hinge_scalar = (hinge_per_mode * mode_weights).sum(dim=-1)  # [B,K,A]

            non_winner_mask = torch.ones(B, A, K, device=dev, dtype=torch.bool)
            non_winner_mask.scatter_(2, winner.unsqueeze(-1), False)
            if sdl_skip_best_m < 0 or sdl_skip_worst_m < 0:
                raise ValueError("sdl_skip_best_m and sdl_skip_worst_m must be non-negative")
            active_non_winners = K - 1
            if sdl_skip_best_m > 0 or sdl_skip_worst_m > 0:
                best_total = min(int(sdl_skip_best_m), K)
                worst_total = min(int(sdl_skip_worst_m), K - best_total)
                skipped_non_winners = max(best_total - 1, 0) + worst_total
                active_non_winners = K - 1 - skipped_non_winners
                if active_non_winners <= 0:
                    raise ValueError("SDL skip mask leaves no active non-winner hypotheses")

                metric_bak = winner_metric.permute(0, 2, 1).detach()
                ranked = metric_bak.argsort(dim=-1, descending=False)
                if best_total > 0:
                    best_idx = ranked[:, :, :best_total]
                    non_winner_mask.scatter_(2, best_idx, False)
                if worst_total > 0:
                    worst_idx = ranked[:, :, K - worst_total:]
                    non_winner_mask.scatter_(2, worst_idx, False)
            loss_ctr = hinge_scalar.permute(0, 2, 1)[non_winner_mask].mean()
            dist_bakl = dist_to_center.permute(0, 2, 1, 3)            # [B,A,K,L]
            nw_dist_mode = dist_bakl[non_winner_mask].reshape(B, A, active_non_winners, L)

            if sdl_std_pull_weight > 0:
                if sdl_std_pull_scale <= 0:
                    raise ValueError("sdl_std_pull_scale must be positive")
                if sdl_mode_std is None:
                    raise ValueError("sdl_std_pull_weight > 0 requires sdl_mode_std")
                std_upper = torch.as_tensor(
                    sdl_mode_std, device=dev, dtype=nw_dist_mode.dtype,
                ).reshape(-1)
                if std_upper.numel() != L:
                    raise ValueError("sdl_mode_std must match L")
                std_upper = std_upper.clamp_min(1e-6) * float(sdl_std_pull_scale)
                loss_std_pull = (
                    F.relu(nw_dist_mode - std_upper.view(1, 1, 1, L)).square()
                    * mode_weights.view(1, 1, 1, L)
                ).sum(dim=-1).mean()
            else:
                loss_std_pull = pred_x1.new_zeros(())
        else:
            zero = pred_x1.new_zeros(())
            loss_ctr = zero
            loss_std_pull = zero

        return loss_ctr, loss_std_pull

    def function_coefficients(self, samples):
        """Convert normalised flow output into physical function coefficients."""
        if self.space not in ("kinematic_function", "sfm_function"):
            raise ValueError("Function coefficients require a dynamics-based function mode")
        if samples.dim() not in (3, 4):
            raise ValueError("Flow samples must be [B,K,D] or [B,K,1,D]")
        if samples.shape[-1] != self.out_dim or (samples.dim() == 4 and samples.shape[2] != 1):
            raise ValueError("Flow sample dimensions do not match the function decoder")
        if self.space == "sfm_function":
            return self.sfm_decoder.denormalize(samples.reshape(
                samples.shape[0], samples.shape[1], self.sfm_decoder.knots, 2,
            ))
        return samples.reshape(
            samples.shape[0], samples.shape[1], self.function.coefficient_count, 2,
        ) * self.function.latent_scale

    def decode_function(self, obs, samples, times=None, *, neighbor_obs=None, neighbor_mask=None,
                        wall_segments=None, wall_mask=None):
        """Decode normalised samples at the regular or a custom physical time grid."""
        if self.space == "dpsf_function":
            return self.dpsf_decoder.decode(
                obs, samples.reshape(obs.shape[0], -1, self.out_dim), times=times,
                neighbor_obs=neighbor_obs, neighbor_mask=neighbor_mask,
                wall_segments=wall_segments, wall_mask=wall_mask,
            )
        if self.space == "sfm_function":
            return self.sfm_decoder.decode(obs, self.function_coefficients(samples), times=times)
        if self.space == "implicit_function":
            if samples.ndim == 4:
                samples = samples.squeeze(2)
            return self.implicit_decoder(samples, times=times)
        return self.function.decode(obs, self.function_coefficients(samples), times=times)

    @torch.no_grad()
    def sample_function(self, obs, **sampling_kwargs):
        """Return callable p_k(t) functions and mode logits, without future input."""
        if self.space not in FUNCTION_SPACES:
            raise ValueError("sample_function requires a function mode")
        samples, logits = self.sample(obs, **sampling_kwargs)
        if self.space == "implicit_function":
            return partial(self.implicit_decoder, samples), logits
        if self.space == "sfm_function":
            return GeneratedSFMFunction(self.sfm_decoder, obs, self.function_coefficients(samples)), logits
        if self.space == "dpsf_function":
            return partial(
                self.decode_function, obs, samples,
                neighbor_obs=sampling_kwargs.get("neighbor_obs"),
                neighbor_mask=sampling_kwargs.get("neighbor_mask"),
                wall_segments=sampling_kwargs.get("wall_segments"),
                wall_mask=sampling_kwargs.get("wall_mask"),
            ), logits
        return GeneratedKinematicFunction(
            self.function.decoder, obs, self.function_coefficients(samples),
        ), logits

    def _forward_implicit_function(self, obs, future):
        if future is None or future.shape != (obs.shape[0], self.pred_len, 2):
            raise ValueError("Implicit function training requires future_local [B, pred_len, 2]")
        batch = obs.shape[0]
        target = future.reshape(batch, 1, 1, self.out_dim).expand(-1, self.K, -1, -1)
        noise = self._noise_source(target, self.K)
        t = torch.rand(batch, device=obs.device, dtype=obs.dtype)
        tau = t[:, None, None, None]
        current = noise.lerp(target, tau)
        context = self._encode(obs, None, None)
        # Keep the flow state visible at every t when regressing its velocity.
        velocity, _ = self._run_network(current, t, context, training=False)
        flow_loss = F.mse_loss(velocity, target - noise)
        endpoint_estimate = current + (1 - tau) * velocity
        decoded = self.decode_function(obs, endpoint_estimate)
        reconstruction = (decoded - future[:, None]).square().mean()
        loss = flow_loss + self.function_reconstruction_weight * reconstruction
        self.latest_function_losses = {
            "reconstruction": reconstruction.detach(), "fm": flow_loss.detach(),
        }
        return loss, reconstruction.item(), 0.0

    def _forward_dynamics_function(
        self, obs, future_local, dct_min, dct_max, *,
        contrastive_weight=0.5, loss_reg_reduction="mean",
        sdl_skip_best_m=0, sdl_skip_worst_m=0, sdl_std_pull_weight=0.0,
        sdl_std_pull_scale=1.0, sdl_mode_std=None, aux_target=None,
        fitted_target=None, fitted_target_mask=None, neighbor_obs=None, neighbor_mask=None,
        wall_segments=None, wall_mask=None, vlm_environment=None, intent_labels=None,
    ):
        if future_local is None:
            raise ValueError("Dynamics function training requires future_local")
        future = future_local[:, 0] if future_local.dim() == 4 else future_local
        if future.shape != (obs.shape[0], self.pred_len, 2):
            raise ValueError("Function training future must be [B,pred_len,2]")
        B, K = obs.shape[0], self.K

        fixed_targets = self.space in ("sfm_function", "dpsf_function")
        decode_kwargs = {
            "neighbor_obs": neighbor_obs, "neighbor_mask": neighbor_mask,
            "wall_segments": wall_segments, "wall_mask": wall_mask,
        }
        if fixed_targets:
            if fitted_target is None or fitted_target.shape != (B, self.out_dim):
                raise ValueError(f"{self.space} requires pre-fitted normalised targets")
            if self.space == "dpsf_function":
                if fitted_target_mask is None or fitted_target_mask.shape != fitted_target.shape:
                    raise ValueError("DPSF training requires a per-parameter supervision mask")
            target_single = fitted_target.reshape(B, 1, self.out_dim)
            reconstructed = self.decode_function(obs, target_single, **decode_kwargs).squeeze(1)
            target = target_single[:, :, None, :]
        else:
            # Only the reconstruction and latent penalties train the future encoder.
            encoded = self.function.encode(obs, future)
            reconstructed = self.function.decode(obs, encoded)
            target = (encoded.detach() / self.function.latent_scale).reshape(B, 1, 1, self.out_dim)
        target = target.expand(B, K, 1, self.out_dim)
        ctx = self._encode(
            obs, neighbor_obs, neighbor_mask, scene_heatmap=None,
            wall_segments=wall_segments, wall_mask=wall_mask,
            vlm_environment=vlm_environment,
        )
        intent_logits = self._intent_logits(ctx)
        if self.intent_mode_count:
            if intent_labels is None or intent_labels.shape != (B,):
                raise ValueError("SFM intent conditioning requires [B] intent labels")
            intent_ids = self._sample_intent_ids(ctx, K)
            intent_ids[:, 0] = intent_labels.long()
        else:
            intent_ids = None
        noise = self._noise_source(target, K)
        t = torch.sigmoid(
            torch.randn(B, device=obs.device) * self.logit_norm_std + self.logit_norm_mean
        )
        tau = t[:, None, None, None]
        y_t = (1 - tau) * noise + tau * target
        if self.space == "dpsf_function":
            # Unobserved pair-time coordinates stay noisy and have no fabricated target.
            y_t = torch.where(fitted_target_mask[:, None, None].bool(), y_t, noise)
        pred_parameters, pred_cls = self._run_network(
            y_t, t, ctx, training=self.training,
            intent_ids=intent_ids,
            vlm_obs=obs, vlm_environment=vlm_environment,
        )

        # Keep the original SFM WTA target: the trajectory projected into the
        # fixed SFM function family. The real future remains the evaluation target.
        prediction = self.decode_function(obs, pred_parameters, **decode_kwargs)
        regression_target = reconstructed if self.space == "sfm_function" else future
        error = (prediction - regression_target[:, None]).norm(dim=-1)
        if self.loss_frame_weight_power > 0:
            horizon = error.shape[-1]
            ramp = 1.0 + torch.linspace(
                0.0, 1.0, horizon, device=error.device, dtype=error.dtype
            ) ** self.loss_frame_weight_power
            weighted = error * (ramp / ramp.mean())
            if loss_reg_reduction == "sum":
                metric = weighted.sum(dim=-1)
            elif loss_reg_reduction == "mean":
                metric = weighted.mean(dim=-1)
            else:
                raise ValueError("loss_reg_reduction must be 'mean' or 'sum'")
        elif loss_reg_reduction == "mean":
            metric = error.mean(dim=-1)
        elif loss_reg_reduction == "sum":
            metric = error.sum(dim=-1)
        else:
            raise ValueError("loss_reg_reduction must be 'mean' or 'sum'")
        metric = metric + self.loss_endpoint_weight * error[..., -1]
        winner = metric.argmin(dim=1)
        winner_loss = metric.gather(1, winner[:, None]).squeeze(1)
        if self.tail_weight > 0:
            length = future[:, -1].norm(dim=-1)
            ratio = (length / length.median().clamp_min(0.5)).clamp(0.5, 2.0)
            weight = (1 + self.tail_weight * (ratio - 1)).clamp_min(0.25)
            loss_reg = (winner_loss * weight).sum() / weight.sum()
        else:
            loss_reg = winner_loss.mean()
        loss_cls = F.cross_entropy(pred_cls.squeeze(-1), winner)
        loss_intent = prediction.new_zeros(())
        if self.intent_mode_count:
            loss_intent = F.cross_entropy(intent_logits, intent_labels.long())

        reconstruction_error = (reconstructed - future).norm(dim=-1)
        loss_reconstruction = (
            reconstruction_error.mean() +
            self.loss_endpoint_weight * reconstruction_error[:, -1].mean()
        )
        if fixed_targets:
            # Supervise the WTA winner in parameter space and keep trajectory SDL across candidates.
            rows = torch.arange(B, device=obs.device)
            winner_parameters = pred_parameters[rows, winner, 0]
            if self.space == "dpsf_function":
                weight = fitted_target_mask.to(winner_parameters.dtype)
                error_squared = (winner_parameters - target[:, 0, 0]).square()
                loss_fm = ((error_squared * weight).sum(-1) / weight.sum(-1).clamp_min(1)).mean()
            else:
                loss_fm = F.mse_loss(winner_parameters, target[:, 0, 0])
                if self.intent_mode_count:
                    rows = torch.arange(B, device=obs.device)
                    intent_match = intent_ids.eq(intent_labels[:, None])
                    intent_metric = metric.masked_fill(~intent_match, float("inf"))
                    intent_winner = intent_metric.argmin(dim=1)
                    intent_parameters = pred_parameters[rows, intent_winner, 0]
                    intent_loss_fm = F.mse_loss(intent_parameters, target[:, 0, 0])
                    loss_fm = 0.5 * (loss_fm + intent_loss_fm)
            representation_loss = self.function_fm_weight * loss_fm
        else:
            loss_fm = F.mse_loss(pred_parameters, target)
            representation_loss = self.function_fm_weight * loss_fm
        if self.space == "kinematic_function" and self.function.decoder.residual_knots:
            # Supervise the base by itself so the residual represents a correction.
            base_only = torch.cat([
                encoded[:, :self.L], torch.zeros_like(encoded[:, self.L:]),
            ], dim=1)
            base_error = (self.function.decode(obs, base_only) - future).norm(dim=-1)
            loss_reconstruction = loss_reconstruction + 0.5 * (
                base_error.mean() + self.loss_endpoint_weight * base_error[:, -1].mean()
            )
        loss_latent = prediction.new_zeros(())
        if self.space == "kinematic_function":
            loss_latent = (encoded / self.function.latent_scale).square().mean()
            representation_loss = (
                representation_loss + self.function_reconstruction_weight * loss_reconstruction
                + self.function_latent_weight * loss_latent
            )

        # Keep SDL in trajectory spectral space; raw parameter distance is not
        # an adequate proxy for diversity of the decoded trajectories.
        if dct_min is None or dct_max is None:
            raise ValueError("Function SDL requires the existing DCT normalisation statistics")
        spectral = dct_1d(prediction)[..., :self.L, :]
        mn, mx = dct_min[:self.L], dct_max[:self.L]
        spectral = 2 * (spectral - mn) / (mx - mn).clamp_min(1e-6) - 1
        loss_ctr, loss_std_pull = self._diversity_losses(
            spectral.unsqueeze(2), winner[:, None], metric[:, :, None],
            sdl_skip_best_m, sdl_skip_worst_m, sdl_std_pull_weight,
            sdl_std_pull_scale, sdl_mode_std,
        )

        loss_aux = prediction.new_zeros(())
        if self.aux_head is not None and aux_target is not None:
            loss_aux = F.mse_loss(
                self.aux_head(ctx), aux_target.reshape(B, 4).to(ctx.dtype),
            )
        loss_repulsion = prediction.new_zeros(())
        if self.repulsion_weight > 0 and K > 1:
            # NMS-style: only near-duplicate candidates are pushed apart, and
            # only for samples whose future actually moves.
            endpoint = prediction[..., -1, :]
            if endpoint.dim() == 4:
                endpoint = endpoint.reshape(B, -1, endpoint.shape[-1])
            distance = torch.cdist(endpoint, endpoint)
            n_modes = distance.shape[1]
            mask = ~torch.eye(n_modes, dtype=torch.bool, device=prediction.device)
            distance = distance[:, mask].reshape(B, -1)
            threshold = 0.25
            near = torch.relu(threshold - distance) / threshold
            sample_pen = near.square().mean(dim=1)
            move = (future[:, -1] - future[:, 0]).norm(dim=-1)
            keep = (move > 0.5).to(sample_pen.dtype)
            loss_repulsion = (sample_pen * keep).sum() / keep.sum().clamp_min(1.0)
        total = (
            loss_reg + self.cls_weight * loss_cls
            + self.intent_loss_weight * loss_intent
            + contrastive_weight * loss_ctr
            + sdl_std_pull_weight * loss_std_pull
            + representation_loss
            + self.repulsion_weight * loss_repulsion
            + self.aux_weight * loss_aux
        )
        self.latest_function_losses = {
            "reconstruction": loss_reconstruction.detach(),
            "fm": loss_fm.detach(), "latent": loss_latent.detach(),
            "intent": loss_intent.detach(),
        }
        return total, loss_reg.item(), loss_cls.item()

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------
    def forward(
        self,
        obs,
        x1,
        neighbor_obs=None,
        neighbor_mask=None,
        dct_min=None,
        dct_max=None,
        contrastive_weight: float = 0.5,
        loss_reg_reduction: str = "mean",
        sdl_skip_best_m: int = 0,
        sdl_skip_worst_m: int = 0,
        sdl_std_pull_weight: float = 0.0,
        sdl_std_pull_scale: float = 1.0,
        sdl_mode_std=None,
        scene_heatmap=None,
        future_local=None,
        aux_target=None,
        parameter_mask=None,
        wall_segments=None,
        wall_mask=None,
        vlm_environment=None,
        intent_labels=None,
    ):
        """Training step. Returns (total_loss, reg_loss_val, cls_loss_val).

        Paper loss: L_FM + cls_weight * L_cls + contrastive_weight * L_SDL.
        """
        if self.space == "implicit_function":
            return self._forward_implicit_function(obs, future_local)
        if self.space in ("kinematic_function", "sfm_function", "dpsf_function"):
            return self._forward_dynamics_function(
                obs, future_local, dct_min, dct_max,
                contrastive_weight=contrastive_weight,
                loss_reg_reduction=loss_reg_reduction,
                sdl_skip_best_m=sdl_skip_best_m, sdl_skip_worst_m=sdl_skip_worst_m,
                sdl_std_pull_weight=sdl_std_pull_weight,
                sdl_std_pull_scale=sdl_std_pull_scale, sdl_mode_std=sdl_mode_std,
                aux_target=aux_target,
                fitted_target=x1,
                fitted_target_mask=parameter_mask,
                neighbor_obs=neighbor_obs, neighbor_mask=neighbor_mask,
                wall_segments=wall_segments, wall_mask=wall_mask,
                vlm_environment=vlm_environment, intent_labels=intent_labels,
            )
        B = obs.shape[0]
        K, A, L = self.K, self.A, self.L
        dev = obs.device

        # Sample t ~ sigmoid(Normal(mu, sigma))
        t = torch.sigmoid(torch.randn(B, device=dev) * self.logit_norm_std + self.logit_norm_mean)

        # Build the target in the configured prediction space.
        if A > 1 and x1.dim() == 3:
            x1_exp = x1[:, None, :, :].expand(B, K, A, -1)
        else:
            x1_exp = x1[:, None, None, :].expand(B, K, A, -1)
        clean = None
        base_future = None
        prior_info = {}
        if self.prior_mode != "noise":
            x0, base_future, prior_info, clean, prior_logits = self._prior_dct(
                obs, dct_min, dct_max, neighbor_obs, neighbor_mask,
            )
        ctx = self._encode(
            self._replace_history(obs, clean) if clean is not None else obs,
            neighbor_obs,
            neighbor_mask,
            scene_heatmap=scene_heatmap,
        )
        if self.prior_mode == "noise":
            x0_exp = self._noise_source(x1, K)
        elif self.use_anchors:
            # x0: [B,K,out] (A=1) 或 [B,A,K,out] (A>1)，K 个模式各自以锚点为起点
            if x0.dim() == 3:
                x0_exp = x0[:, :, None, :]
            else:
                x0_exp = x0.permute(0, 2, 1, 3)
        elif self.multi_prior:
            if x0.dim() == 3 and x0.shape[1] == K:
                # Conditional function mixture already returns exactly K
                # distinct initial trajectories.
                x0_exp = x0[:, :, None, :]
            else:
                index = self._prior_index(
                    prior_logits, K, x0.device, self.prior.num_families
                )
            if x0.dim() == 3 and x0.shape[1] != K:
                gathered = x0.gather(
                    1,
                    index[..., None].expand(-1, -1, x0.shape[-1]),
                )
                x0_exp = gathered[:, :, None, :]
            elif x0.dim() != 3:
                gathered = x0.gather(
                    2,
                    index[..., None].expand(
                        -1, -1, -1, x0.shape[-1]
                    ),
                )
                x0_exp = gathered.permute(0, 2, 1, 3)
        elif x0.dim() == 2:
            x0_exp = x0[:, None, None, :].expand(B, K, 1, -1)
        else:
            x0_exp = x0[:, None].expand(B, K, A, -1)
        source = x0_exp
        if self.prior_mode != "noise":
            source = source + self.prior_noise * torch.randn_like(source)
        t_exp = t[:, None, None, None]
        y_t = (1 - t_exp) * source + t_exp * x1_exp

        pred_x1, pred_cls = self._run_network(y_t, t, ctx, training=self.training)
        if self.prior_mode == "function":
            if self.multi_prior:
                loss_prior = (
                    x0_exp - x1_exp
                ).abs().min(dim=1).values.mean()
            else:
                loss_prior = (x0_exp - x1_exp).abs().mean()
        else:
            loss_prior = x0_exp.new_zeros(())
        scorer_logits = prior_info.get("scorer_logits")
        if scorer_logits is not None and self.prior_mode == "function":
            if future_local is not None and self.multi_prior:
                if base_future.dim() == 4:
                    prior_error = (
                        base_future - future_local[:, None]
                    ).norm(dim=-1).mean(dim=-1)
                    scorer_target = prior_error.argmin(dim=1)
                    scorer_loss = F.cross_entropy(
                        scorer_logits, scorer_target
                    )
                else:
                    prior_error = (
                        base_future - future_local[:, :, None]
                    ).norm(dim=-1).mean(dim=-1)
                    scorer_target = prior_error.argmin(dim=-1)
                    scorer_loss = F.cross_entropy(
                        scorer_logits.reshape(
                            -1, self.prior.num_families
                        ),
                        scorer_target.reshape(-1),
                    )
            elif x0.dim() == 3:
                prior_error = (
                    x0 - x1[:, None]
                ).abs().mean(dim=-1)
                scorer_target = prior_error.argmin(dim=1)
                scorer_loss = F.cross_entropy(
                    scorer_logits, scorer_target
                )
            else:
                prior_error = (
                    x0 - x1[:, :, None]
                ).abs().mean(dim=-1)
                scorer_target = prior_error.argmin(dim=-1)
                scorer_loss = F.cross_entropy(
                    scorer_logits.reshape(
                        -1, self.prior.num_families
                    ),
                    scorer_target.reshape(-1),
                )
        else:
            scorer_loss = x1.new_zeros(())
        if self.prior_mode == "noise":
            # A pure-noise baseline does not train the unused prior/denoiser.
            denoise_null_loss = pred_x1.new_zeros(())
            reconstruction_loss = pred_x1.new_zeros(())
            clean_smooth_loss = pred_x1.new_zeros(())
        else:
            residual = prior_info["residual"]
            if neighbor_mask is not None:
                flat_mask = neighbor_mask.reshape(
                    -1, *neighbor_mask.shape[-2:]
                )
                no_neighbor = ~flat_mask.any(dim=2).any(dim=1)
            else:
                no_neighbor = torch.ones(
                    residual.shape[0], dtype=torch.bool, device=dev,
                )
            denoise_null_loss = (
                residual.norm(dim=-1).mean(dim=-1)
                * no_neighbor.to(residual.dtype)
            ).mean()
            reconstruction_loss = prior_info["reconstruction"]
            clean_history = prior_info["clean_history"]
            clean_smooth_loss = (
                clean_history[:, 2:]
                - 2.0 * clean_history[:, 1:-1]
                + clean_history[:, :-2]
            ).pow(2).mean()
        function_smooth_loss = prior_info.get(
            "function_smoothness",
            pred_x1.new_zeros(()),
        )
        kinematic_loss = prior_info.get(
            "physics_loss",
            pred_x1.new_zeros(()),
        )

        # ------- Regression / classifier loss -------
        if dct_min is None or dct_max is None:
            raise ValueError("model.forward() requires dct_min and dct_max for denormalised-DCT WTA loss")
        pred_modes = pred_x1.reshape(B, K, A, L, 2)
        x1_modes = x1_exp.reshape(B, K, A, L, 2)
        mn = dct_min[:L]
        mx = dct_max[:L]
        pred_denorm = (pred_modes + 1.0) / 2.0 * (mx - mn) + mn
        x1_denorm = (x1_modes + 1.0) / 2.0 * (mx - mn) + mn
        if self.loss_space == "trajectory":
            # Compare decoded future functions. Winner selection, classifier
            # labels and regression then operate in the same geometry used by
            # ADE/FDE evaluation.
            pred_loss_space = self.decode_low_trajectory(pred_denorm)
            x1_loss_space = self.decode_low_trajectory(x1_denorm)
            err = (pred_loss_space - x1_loss_space).norm(dim=-1)
        else:
            err = (pred_denorm - x1_denorm).norm(dim=-1)
        if loss_reg_reduction == "mean":
            err_scalar = err.mean(dim=-1)             # [B,K,A]
        elif loss_reg_reduction == "sum":
            err_scalar = err.sum(dim=-1)
        else:
            raise ValueError(f"Unknown loss_reg_reduction: {loss_reg_reduction}")
        err_for_loss = err_scalar
        if self.loss_space == "trajectory" and self.loss_endpoint_weight > 0:
            err_for_loss = (
                err_for_loss
                + self.loss_endpoint_weight * err[..., -1]
            )
        winner_metric = err_scalar
        if self.loss_space == "trajectory":
            winner_metric = err_for_loss

        winner = winner_metric.argmin(dim=1)                 # [B, A]
        winner_loss = err_for_loss.gather(1, winner.unsqueeze(1).expand(B, 1, A)).squeeze(1)
        if self.tail_weight > 0 and future_local is not None:
            # 长尾加权：GT 未来里程越大，回归损失权重越高，缓解外推不足
            end_len = future_local.norm(dim=-1)[..., -1].to(winner_loss.dtype)
            ratio = (end_len / end_len.median().clamp_min(0.5)).clamp(0.5, 2.0)
            weight = (1.0 + self.tail_weight * (ratio - 1.0)).clamp_min(0.25)
            if weight.dim() == 1:
                weight = weight[:, None]
            loss_reg = (winner_loss * weight).sum() / weight.expand_as(
                winner_loss
            ).sum()
        else:
            loss_reg = winner_loss.mean()

        cls_logits = pred_cls.permute(0, 2, 1).reshape(B * A, K)
        loss_cls = F.cross_entropy(cls_logits, winner.reshape(B * A))

        # ------- 高模回归：胜出模式的低模 -> 高频 DCT 系数 --------------------
        loss_high = pred_x1.new_zeros(())
        if self.high_head is not None and future_local is not None:
            H = self.pred_len - L
            fut = future_local if future_local.dim() == 4 else future_local[:, None]
            # fut: [B,A,T,2] -> GT 全模 DCT 的高频部分
            gt_high = self.basis_encode(fut.reshape(-1, fut.shape[-2], 2))
            gt_high = gt_high.reshape(*fut.shape[:3], 2)[..., L:, :]
            # 低模走 detach，避免高模损失反向扰乱 WTA 的模式分配
            low_det = pred_denorm.detach()
            high_all = self.high_head(low_det.flatten(3)).reshape(
                B, K, A, H, 2
            ) + self.high_prior.view(1, 1, 1, H, 2)
            gather_idx = winner[:, None, :, None, None].expand(B, 1, A, H, 2)
            high_win = high_all.gather(1, gather_idx).squeeze(1)     # [B,A,H,2]
            if self.high_curv_weight > 0:
                # 按 GT 未来转角加权：转弯样本的高模更重要
                step = torch.diff(fut, dim=-2)
                head_v, tail_v = step[..., -1, :], step[..., 0, :]
                cos = (head_v * tail_v).sum(-1) / (
                    head_v.norm(dim=-1) * tail_v.norm(dim=-1) + 1e-6
                )
                turn = torch.acos(cos.clamp(-1.0, 1.0)) / math.pi   # [B,A]，0..1
                point_err = (high_win - gt_high).pow(2).flatten(2).mean(-1)
                weight = 1.0 + self.high_curv_weight * turn
                loss_high = (point_err * weight).sum() / weight.sum()
            else:
                loss_high = F.mse_loss(high_win, gt_high)

        loss_ctr, loss_std_pull = self._diversity_losses(
            pred_x1.reshape(B, K, A, L, 2), winner, winner_metric,
            sdl_skip_best_m, sdl_skip_worst_m, sdl_std_pull_weight,
            sdl_std_pull_scale, sdl_mode_std,
        )

        # ------- Lateral bias + mode repulsion --------------------------------
        loss_prior_bias = pred_x1.new_zeros(())
        if base_future is not None and self.prior_bias_weight > 0 and base_future.dim() == 4:
            # base_future: [B, F, T, 2]; dim 1 is the heading-aligned lateral axis.
            lateral_mean = base_future[..., 1].mean(dim=-1)      # [B, F]
            loss_prior_bias = lateral_mean.square().mean()

        loss_aux = pred_x1.new_zeros(())
        if self.aux_head is not None and aux_target is not None:
            ctx_agent = (
                ctx if ctx.dim() == 3 else ctx[:, None, :].expand(B, self.A, -1)
            )
            pred_aux = self.aux_head(
                ctx_agent.reshape(B * self.A, -1)
            ).reshape(B, self.A, 4)
            loss_aux = F.mse_loss(
                pred_aux, aux_target.reshape(B, self.A, 4).to(pred_aux.dtype),
            )

        loss_repulsion = pred_x1.new_zeros(())
        if self.repulsion_weight > 0 and K > 1:
            # NMS-style near-duplicate suppression (see the SFM branch above).
            points = pred_denorm[..., -1, :]
            if points.dim() == 4:
                points = points.reshape(B, -1, points.shape[-1])  # [B, K*A, 2]
            dist = torch.cdist(points, points)                    # [B, K*A, K*A]
            n = dist.shape[1]
            eye = torch.eye(n, dtype=torch.bool, device=dev)
            dist = dist[:, ~eye].reshape(B, -1)
            threshold = 0.25
            near = torch.relu(threshold - dist) / threshold
            sample_pen = near.square().mean(dim=1)
            move = (future[:, -1] - future[:, 0]).norm(dim=-1)
            keep = (move > 0.5).to(sample_pen.dtype)
            loss_repulsion = (sample_pen * keep).sum() / keep.sum().clamp_min(1.0)

        total = (
            loss_reg
            + self.cls_weight * loss_cls
            + contrastive_weight * loss_ctr
            + sdl_std_pull_weight * loss_std_pull
            + self.prior_weight * loss_prior
            + self.scorer_weight * scorer_loss
            + self.prior_bias_weight * loss_prior_bias
            + self.repulsion_weight * loss_repulsion
            + self.denoise_null_weight * denoise_null_loss
            + self.reconstruction_weight * reconstruction_loss
            + self.clean_smooth_weight * clean_smooth_loss
            + self.function_smooth_weight * function_smooth_loss
            + self.kinematic_weight * kinematic_loss
            + self.high_weight * loss_high
            + self.aux_weight * loss_aux
        )
        return total, loss_reg.item(), loss_cls.item()

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    @staticmethod
    def _sampling_schedule(
        steps: int,
        solver: str,
        lin_poly_p: int,
        lin_poly_long_step: int,
    ) -> list[tuple[float, float]]:
        if steps < 1:
            raise ValueError("steps must be at least 1")
        if solver == "euler":
            dt = 1.0 / steps
            return [(i * dt, dt) for i in range(steps)]
        if solver != "lin_poly":
            raise ValueError(f"Unknown sampling solver: {solver}")
        if lin_poly_p < 1:
            raise ValueError("lin_poly_p must be at least 1")
        if lin_poly_long_step < 1:
            raise ValueError("lin_poly_long_step must be at least 1")

        # Two-stage schedule: small linear steps near t=0, then polynomially
        # increasing step sizes.
        n_steps_lin = steps // 2
        n_steps_poly = steps - n_steps_lin
        dt_lin = 1.0 / lin_poly_long_step

        t_lin = [dt_lin * i for i in range(n_steps_lin)]
        dt_lin_ls = [dt_lin] * n_steps_lin

        if n_steps_poly == 0:
            return list(zip(t_lin, dt_lin_ls))

        t_poly_start = (t_lin[-1] + dt_lin) if t_lin else 0.0
        if t_poly_start >= 1.0:
            raise ValueError(
                "lin_poly_long_step is too small for the requested number of steps"
            )
        denom = float(n_steps_poly ** lin_poly_p)
        t_poly = [
            t_poly_start
            + (1.0 - t_poly_start) * float(i ** lin_poly_p) / denom
            for i in range(n_steps_poly + 1)
        ]
        dt_poly = [t_poly[i + 1] - t_poly[i] for i in range(n_steps_poly)]
        return list(zip(t_lin + t_poly[:-1], dt_lin_ls + dt_poly))

    @torch.no_grad()
    def sample(self, obs, K: int = 20, steps: int = 3, neighbor_obs=None, neighbor_mask=None,
               scene_heatmap=None, solver: str = "euler", lin_poly_p: int = 5,
               lin_poly_long_step: int = 1000, tied_noise: bool = False,
               dct_min=None, dct_max=None, wall_segments=None, wall_mask=None, vlm_environment=None):
        """K-parallel ODE sampling with independent Gaussian noise by default.

        Returns:
            x:         [B, K, out_dim] (A=1) or [B, K, A, out_dim] (A>1)
            cls_logits same shape minus last dim
        """
        B = obs.shape[0]
        A = self.A
        dev = obs.device
        if K < 1:
            raise ValueError("K must be at least 1")
        if K > self.K:
            raise ValueError(f"K={K} exceeds the model capacity K={self.K}")

        clean = None
        if self.prior_mode != "noise" and dct_min is not None and dct_max is not None:
            x0, _, _, clean, prior_logits = self._prior_dct(
                obs, dct_min, dct_max, neighbor_obs, neighbor_mask,
            )
        ctx = self._encode(
            self._replace_history(obs, clean) if clean is not None else obs,
            neighbor_obs,
            neighbor_mask,
            scene_heatmap=scene_heatmap,
            wall_segments=wall_segments, wall_mask=wall_mask,
            vlm_environment=vlm_environment,
        )
        intent_ids = self._sample_intent_ids(ctx, K)
        if self.prior_mode == "noise":
            x = self._noise_source(obs, K, tied_noise=tied_noise)
        elif dct_min is not None and dct_max is not None:
            if self.use_anchors:
                # 每个锚点即一个模式的初始状态
                if x0.dim() == 3:
                    base_k = x0[:, :, None, :]
                else:
                    base_k = x0.permute(0, 2, 1, 3)
                if tied_noise:
                    x = base_k + self.prior_noise * torch.randn(
                        B, 1, 1, self.out_dim, device=dev
                    )
                else:
                    x = base_k + self.prior_noise * torch.randn(
                        B, K, A, self.out_dim, device=dev
                    )
            elif self.multi_prior:
                if x0.dim() == 3 and x0.shape[1] >= K:
                    base_k = x0[:, :K, None, :]
                else:
                    index = self._prior_index(
                        prior_logits, K, dev, self.prior.num_families
                    )
                if x0.dim() == 3 and x0.shape[1] < K:
                    gathered = x0.gather(
                        1,
                        index[..., None].expand(-1, -1, x0.shape[-1]),
                    )
                    base_k = gathered[:, :, None, :]
                elif x0.dim() != 3:
                    gathered = x0.gather(
                        2,
                        index[..., None].expand(
                            -1, -1, -1, x0.shape[-1]
                        ),
                    )
                    base_k = gathered.permute(0, 2, 1, 3)
                if tied_noise:
                    x = base_k + self.prior_noise * torch.randn(
                        B, 1, A, self.out_dim, device=dev
                    )
                else:
                    x = base_k + self.prior_noise * torch.randn(
                        B, K, A, self.out_dim, device=dev
                    )
            elif x0.dim() == 2:
                base_x = x0[:, None, None, :].expand(B, 1, 1, -1)
                if tied_noise:
                    x = (
                        base_x
                        + self.prior_noise * torch.randn(
                            B, 1, A, self.out_dim, device=dev
                        )
                    ).expand(B, K, A, -1).clone()
                else:
                    x = base_x + self.prior_noise * torch.randn(
                        B, K, A, self.out_dim, device=dev
                    )
            else:
                base_x = x0[:, None].expand(B, 1, A, -1)
                if tied_noise:
                    x = (
                        base_x
                        + self.prior_noise * torch.randn(
                            B, 1, A, self.out_dim, device=dev
                        )
                    ).expand(B, K, A, -1).clone()
                else:
                    x = base_x + self.prior_noise * torch.randn(
                        B, K, A, self.out_dim, device=dev
                    )
        else:
            x = self._noise_source(obs, K, tied_noise=tied_noise)

        pred_cls = None
        for t_val, dt in self._sampling_schedule(
            steps, solver, lin_poly_p, lin_poly_long_step,
        ):
            t = torch.full((B,), t_val, device=dev)
            prediction, pred_cls = self._run_network(
                x, t, ctx, training=False,
                intent_ids=intent_ids,
                vlm_obs=obs, vlm_environment=vlm_environment,
            )
            if self.space == "implicit_function":
                x = x + prediction * dt
            else:
                denom = max(1.0 - t_val, 1e-5)
                x = x + (prediction - x) / denom * dt

        if self.space == "implicit_function":
            return x.squeeze(2), None
        if A > 1:
            return x, pred_cls
        return x.squeeze(2), pred_cls.squeeze(2)
