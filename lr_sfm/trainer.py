"""Training loop and best-of-K evaluation for LR-SFM.

Trains with AdamW + warm-up cosine + EMA + grad-clip. Evaluates best-of-K
minADE / minFDE / CRPS, with optional KDE-NLL.
"""
import copy
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from .dct import complete_dct_high_modes, fit_dct_high_linear, idct_1d, set_seed
from .ema import EMA
from .implicit import FUNCTION_SPACES
from .vlm import vlm_batch


@torch.no_grad()
def _fit_endpoint_intents(future: torch.Tensor, modes: int, iterations: int = 20):
    """Fit fold-local endpoint intent labels without writing dataset files."""
    if future.ndim != 3 or future.shape[-1] != 2:
        raise ValueError("Intent fitting expects [N,T,2] future trajectories")
    points = future[:, -1].float()
    count = points.shape[0]
    modes = min(int(modes), count)
    if modes < 1:
        raise ValueError("Intent fitting requires at least one training sample")
    centers = points.new_empty(modes, 2)
    centers[0] = points.mean(dim=0)
    distance = (points - centers[0]).square().sum(dim=-1)
    for index in range(1, modes):
        chosen = distance.argmax()
        centers[index] = points[chosen]
        distance = torch.minimum(
            distance, (points - centers[index]).square().sum(dim=-1),
        )
    for _ in range(iterations):
        labels = (torch.cdist(points, centers)).argmin(dim=1)
        updated = []
        for index in range(modes):
            members = points[labels == index]
            updated.append(members.mean(dim=0) if len(members) else centers[index])
        new_centers = torch.stack(updated)
        if torch.allclose(new_centers, centers, atol=1e-5, rtol=1e-4):
            centers = new_centers
            break
        centers = new_centers
    labels = torch.cdist(points, centers).argmin(dim=1)
    return labels.long(), centers


def _kde_nll_batch(pred: torch.Tensor, gt: torch.Tensor, *,
                   log_pdf_lower_bound: float = -20.0) -> torch.Tensor:
    """Per-timestep Gaussian KDE NLL for K trajectory samples.

    ``pred`` is ``[B, K, T, 2]`` and ``gt`` is ``[B, T, 2]``. The return value
    is one NLL per batch item, averaged over future timesteps. This metric is
    evaluation-only and intentionally stays on CPU because SciPy's
    ``gaussian_kde`` is the common reference implementation in this codebase.
    """
    from scipy.stats import gaussian_kde

    pred_np = pred.detach().cpu().numpy()
    gt_np = gt.detach().cpu().numpy()
    B, _, T, _ = pred_np.shape
    out = np.zeros(B, dtype=np.float64)
    for b in range(B):
        ll = 0.0
        for t in range(T):
            try:
                kde = gaussian_kde(pred_np[b, :, t].T)
                log_pdf = kde.logpdf(gt_np[b, t])[0]
            except np.linalg.LinAlgError:
                log_pdf = log_pdf_lower_bound
            ll += max(float(log_pdf), log_pdf_lower_bound)
        out[b] = -ll / T
    return torch.from_numpy(out).to(device=pred.device, dtype=pred.dtype)


def _snapshot_rng():
    state = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state):
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _fmt4(x: float) -> str:
    """Format ADE/FDE with enough precision for tuning runs."""
    return f"{x:.4f}"


def _aux_targets(fut: torch.Tensor) -> torch.Tensor:
    """构造辅助头监督：终点位移(米/6) 与首末转角 (sin, cos)。

    ``fut`` 为 ``[N, T, 2]`` 或 ``[N, A, T, 2]``，返回 ``[N, A, 4]``。
    """
    if fut.dim() == 3:
        fut = fut[:, None]
    head = fut[..., 1, :] - fut[..., 0, :]
    tail = fut[..., -1, :] - fut[..., -2, :]
    cross = head[..., 0] * tail[..., 1] - head[..., 1] * tail[..., 0]
    dot = (head * tail).sum(dim=-1)
    angle = torch.atan2(cross, dot)
    return torch.cat(
        [
            fut[..., -1, :] / 6.0,
            torch.sin(angle)[..., None],
            torch.cos(angle)[..., None],
        ],
        dim=-1,
    )


def _scene_batch(scene_map: torch.Tensor | None,
                 index,
                 device: torch.device) -> torch.Tensor | None:
    if scene_map is None:
        return None
    if isinstance(scene_map, np.ndarray):
        if isinstance(index, slice):
            scene_np = scene_map[index]
        else:
            idx = index.detach().cpu().numpy() if torch.is_tensor(index) else index
            scene_np = scene_map[idx]
        scene = torch.from_numpy(np.array(scene_np, copy=True))
        if scene.dtype == torch.uint8:
            scene = scene.float().div(255.0)
        else:
            scene = scene.float()
        return scene.to(device, non_blocking=True)
    if isinstance(index, slice):
        scene = scene_map[index]
    else:
        idx = index.to(scene_map.device) if scene_map.is_cuda else index.detach().cpu()
        scene = scene_map[idx]
    if scene.dtype == torch.uint8:
        scene = scene.float().div(255.0)
    else:
        scene = scene.float()
    return scene.to(device, non_blocking=True)


def _dct_padding(stats: dict, L: int, dev: torch.device):
    """Return train-only high-DCT padding tensors for the current L."""
    train_mean = stats["train_dct_mean"].to(dev)
    full_frames = int(train_mean.shape[-2])
    mode = stats.get("padding", "mean")
    if mode not in {"mean", "zero", "linear"}:
        raise ValueError(f"Unknown DCT padding mode: {mode}")
    mean_high = None if mode == "zero" else train_mean[L:]

    linear_weight = None
    if mode == "linear" and L < full_frames:
        key = f"dct_high_linear_weight_L{L}"
        if key not in stats:
            full = stats.get("train_dct_full")
            if full is None:
                raise ValueError("padding='linear' requires stats['train_dct_full']")
            full = full.to(dev)
            stats[key] = fit_dct_high_linear(
                full[..., :L, :],
                full[..., L:, :],
                ridge=1e-4,
            ).to(dev)
        linear_weight = stats[key].to(dev)
    return mean_high, linear_weight, full_frames


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train(model, data, stats, *,
          epochs: int = 150,
          bs: int = 256,
          lr: float = 2e-4,
          weight_decay: float = 0.01,
          optimizer: str = "adamw",
          ema_decay: float = 0.995,
          warmup_frac: float = 0.05,
          forward_kwargs: dict,
          eval_fn,
          eval_every: int = 5,
          selection_metric: str = "ade",
          save_path: str | None = None,
          name: str = "model",
          sdl_stop_epoch: int = 0):
    """Train ``model`` with AdamW + warm-up cosine + EMA + grad-clip.

    ``forward_kwargs`` is passed verbatim to ``model.forward`` each step (e.g. the
    DCT min/max buffers and loss weights). ``eval_fn(ema_model)`` should return
    ``"minADE"`` and ``"minFDE"``; by default the best EMA state is kept by lowest
    minADE, with optional FDE-focused selection for tuning.
    """
    if selection_metric not in {"ade", "fde", "ade_fde"}:
        raise ValueError(f"Unknown selection_metric: {selection_metric}")
    train_obs      = data["train_obs"]
    train_dct_norm = data["train_dct_norm"]
    train_pred_rel = data.get("train_pred_rel")
    train_nbr_obs  = data["train_nbr_obs"]
    train_nbr_mask = data["train_nbr_mask"]
    train_walls = data.get("train_wall_segments")
    train_wall_mask = data.get("train_wall_mask")
    N = len(train_obs)
    function_space = getattr(model, "space", "dct") in FUNCTION_SPACES
    sfm_space = getattr(model, "space", "dct") == "sfm_function"
    dpsf_space = getattr(model, "space", "dct") == "dpsf_function"
    train_parameter_mask = None
    if function_space and train_pred_rel is None:
        # Recover the existing target inside training without changing data files.
        full_dct = stats.get("train_dct_full")
        if full_dct is None:
            raise ValueError("Function training requires future trajectories or full DCT targets")
        train_pred_rel = idct_1d(full_dct)
    train_scene_map = data.get("train_scene_map")                # [N, G, G] or None
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if bs < 1:
        raise ValueError("bs must be at least 1")
    if sdl_stop_epoch < 0:
        raise ValueError("sdl_stop_epoch must be non-negative")
    if N < 1:
        raise ValueError("training data is empty")
    iters_per_epoch = (N + bs - 1) // bs
    total_iters = epochs * iters_per_epoch
    warmup_iters = min(total_iters, max(1, int(total_iters * warmup_frac)))

    if optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(1e-6 / lr, s / warmup_iters))
    if total_iters > warmup_iters:
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_iters - warmup_iters, eta_min=1e-6)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], milestones=[warmup_iters])
    else:
        sched = warmup

    best_score = float("inf")
    best_state = None

    coord_space = getattr(model, "space", "dct") == "coord"
    spline_space = getattr(model, "space", "dct") == "spline"
    if (getattr(model, "learned_basis", False) or spline_space) and not coord_space:
        # 可学习正交基：训练目标、归一化统计和高模填充都要用该基重新编码
        if train_pred_rel is None:
            raise ValueError(
                "learned_basis/spline requires data['train_pred_rel']"
            )
        with torch.no_grad():
            fut = train_pred_rel.to(train_obs.device)
            flat = fut.reshape(-1, fut.shape[-2], 2)
            coeff = model.basis_encode(flat)
            mn, mx = coeff.amin(dim=0), coeff.amax(dim=0)
            stats["minmax_min"] = mn
            stats["minmax_max"] = mx
            stats["train_dct_mean"] = coeff.mean(dim=0)
            stats["train_dct_full"] = coeff
            # 高模线性插值权重依赖上述统计量，重新计算后需失效旧缓存
            stats.pop(f"dct_high_linear_weight_L{model.L}", None)
            train_dct_norm = (
                2.0 * (coeff - mn) / (mx - mn).clamp_min(1e-6) - 1.0
            ).reshape_as(coeff)

    if sfm_space:
        # Fit all future frames once. Inference uses the same frozen geometry
        # and the coefficient statistics saved with the checkpoint.
        decoder = model.sfm_decoder
        with torch.no_grad():
            parameters = decoder.fit_parameters(train_obs, train_pred_rel)
            lower, upper = parameters.amin(dim=0), parameters.amax(dim=0)
            decoder.parameter_mean.copy_((lower + upper) / 2)
            decoder.parameter_scale.copy_(((upper - lower) / 2).clamp_min(5e-7))
            train_x1 = decoder.normalize(parameters).flatten(1)

            fitted = decoder.decode(train_obs, parameters)
            error = (fitted - train_pred_rel).norm(dim=-1)
            singular_values = torch.linalg.svdvals(decoder.design)
            condition = (singular_values[0] / singular_values[-1]).item()
            coefficient_std = parameters.std(dim=0, unbiased=False).cpu().tolist()
            levels = parameters.new_tensor([0.05, 0.5, 0.95])
            coefficient_quantiles = torch.quantile(parameters, levels, dim=0).cpu().tolist()
            print(
                f"SFM fixed fit: ADE={error.mean().item():.4f} "
                f"FDE={error[:, -1].mean().item():.4f} condition={condition:.2g} "
                f"coefficient_std={coefficient_std} "
                f"coefficient_p05_p50_p95={coefficient_quantiles}", flush=True,
            )
            del fitted, error, parameters
    elif dpsf_space:
        decoder = model.dpsf_decoder
        with torch.no_grad():
            targets, target_masks = [], []
            for start in range(0, N, bs):
                rows = slice(start, start + bs)
                values, mask = decoder.fit_targets(
                    train_obs[rows], train_pred_rel[rows],
                    train_nbr_obs[rows] if train_nbr_obs is not None else None,
                    train_nbr_mask[rows] if train_nbr_mask is not None else None,
                    return_mask=True,
                    wall_segments=train_walls[rows] if train_walls is not None else None,
                    wall_mask=train_wall_mask[rows] if train_wall_mask is not None else None,
                )
                targets.append(values)
                target_masks.append(mask)
            parameters = torch.cat(targets)
            train_parameter_mask = torch.cat(target_masks)
            weights = train_parameter_mask.to(parameters.dtype)
            counts = weights.sum(dim=0)
            mean = (parameters * weights).sum(dim=0) / counts.clamp_min(1)
            variance = ((parameters - mean).square() * weights).sum(dim=0) / counts.clamp_min(1)
            scale = torch.where(counts > 0, variance.sqrt().clamp_min(0.1), torch.ones_like(mean))
            decoder.parameter_mean.copy_(mean)
            decoder.parameter_scale.copy_(scale)
            train_x1 = ((parameters - mean) / scale).masked_fill(~train_parameter_mask, 0.0)
            del parameters, weights, targets, target_masks
    elif function_space:
        train_x1 = None
    elif coord_space:
        # 坐标空间：x1 直接用归一化的未来坐标，不做 DCT
        fut = train_pred_rel
        mn, mx = stats["minmax_min"], stats["minmax_max"]
        if fut.dim() == 3:                              # [N, T, 2]
            fut = fut[:, None]
        train_x1 = (2.0 * (fut - mn) / (mx - mn).clamp_min(1e-6) - 1.0)
        if model.A == 1:
            train_x1 = train_x1.reshape(N, model.out_dim)
        else:
            train_x1 = train_x1.reshape(N, model.A, model.out_dim)
    elif train_dct_norm.dim() == 4:                 # [N, A, L, 2]
        train_x1 = train_dct_norm[:, :, :model.L, :].reshape(N, model.A, model.out_dim)
    else:                                          # [N, L, 2]
        train_x1 = train_dct_norm[:, :model.L, :].reshape(N, model.out_dim)

    train_intent_labels = None
    if getattr(model, "intent_mode_count", 0):
        train_intent_labels, intent_centers = _fit_endpoint_intents(
            train_pred_rel.to(train_obs.device), model.intent_mode_count,
        )
        counts = torch.bincount(
            train_intent_labels, minlength=model.intent_mode_count,
        ).tolist()
        print(
            f"SFM intent modes={model.intent_mode_count} "
            f"counts={counts} centers={intent_centers.detach().cpu().tolist()}",
            flush=True,
        )

    ema = EMA(model, decay=ema_decay)
    forward_kwargs = forward_kwargs.copy()
    if float(forward_kwargs.get("sdl_std_pull_weight", 0.0)) > 0:
        if coord_space:
            train_modes = train_x1.reshape(N, model.A, model.L, 2)
        elif train_dct_norm.dim() == 4:
            train_modes = train_dct_norm[:, :, :model.L, :]
        else:
            train_modes = train_dct_norm[:, None, :model.L, :]
        forward_kwargs["sdl_mode_std"] = train_modes.std(
            dim=(0, 1, 3), unbiased=False,
        ).clamp_min(1e-6).detach()

    train_aux = None
    if getattr(model, "aux_head", None) is not None:
        if train_pred_rel is None:
            raise ValueError("aux_head=1 requires data['train_pred_rel']")
        train_aux = _aux_targets(train_pred_rel.to(train_obs.device))

    pbar = tqdm(range(1, epochs + 1), desc=name, dynamic_ncols=True)
    best_ade = best_fde = float("nan")
    sdl_scheduled_keys = (
        "contrastive_weight",
        "sdl_std_pull_weight",
    )
    base_sdl_weights = {
        key: float(forward_kwargs.get(key, 0.0))
        for key in sdl_scheduled_keys
    }
    has_sdl_schedule = sdl_stop_epoch > 0
    for ep in pbar:
        model.train()
        tot, tot_reg, n = 0.0, 0.0, 0
        function_totals = {"reconstruction": 0.0, "fm": 0.0, "latent": 0.0, "intent": 0.0}
        order = torch.randperm(N, device=train_obs.device)
        ep_forward_kwargs = forward_kwargs
        if has_sdl_schedule and any(v != 0.0 for v in base_sdl_weights.values()):
            sdl_scale = 1.0
            if sdl_stop_epoch > 0 and ep > sdl_stop_epoch:
                sdl_scale = 0.0
            ep_forward_kwargs = forward_kwargs.copy()
            for key, value in base_sdl_weights.items():
                ep_forward_kwargs[key] = value * sdl_scale
        for start in range(0, N, bs):
            bi = order[start:start + bs]
            obs_b = train_obs[bi]
            x1_b  = train_x1[bi] if train_x1 is not None else None
            scene_b = _scene_batch(train_scene_map, bi, obs_b.device)
            opt.zero_grad()
            total, reg, _ = model(
                obs_b, x1_b,
                neighbor_obs=train_nbr_obs[bi] if train_nbr_obs is not None else None,
                neighbor_mask=train_nbr_mask[bi] if train_nbr_mask is not None else None,
                dct_min=stats["minmax_min"],
                dct_max=stats["minmax_max"],
                scene_heatmap=scene_b,
                future_local=(
                    train_pred_rel[bi]
                    if train_pred_rel is not None
                    else None
                ),
                aux_target=train_aux[bi] if train_aux is not None else None,
                parameter_mask=train_parameter_mask[bi] if train_parameter_mask is not None else None,
                wall_segments=train_walls[bi] if train_walls is not None else None,
                wall_mask=train_wall_mask[bi] if train_wall_mask is not None else None,
                vlm_environment=vlm_batch(data, "train", bi, obs_b.device),
                intent_labels=(train_intent_labels[bi] if train_intent_labels is not None else None),
                **ep_forward_kwargs,
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); ema.update(model)
            tot += total.item(); tot_reg += reg; n += 1
            if function_space:
                for key, value in model.latest_function_losses.items():
                    function_totals[key] += float(value.item())

        if ep % eval_every == 0 or ep == epochs:
            res = eval_fn(ema.shadow)
            if selection_metric == "fde":
                score = res["minFDE"]
            elif selection_metric == "ade_fde":
                score = res["minADE"] + res["minFDE"]
            else:
                score = res["minADE"]
            if score < best_score:
                best_score = score
                best_ade, best_fde = res["minADE"], res["minFDE"]
                best_state = copy.deepcopy(ema.state_dict())
                if save_path is not None:
                    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                    torch.save({
                        "ema": best_state, "epoch": ep,
                        "space": model.space, "prior_mode": model.prior_mode,
                    }, save_path)

        postfix = {
            "ADE": _fmt4(best_ade) if best_ade == best_ade else "—",
            "FDE": _fmt4(best_fde) if best_fde == best_fde else "—",
            "loss": f"{tot/n:.3f}",
        }
        if sfm_space or dpsf_space:
            postfix.update(fit=f"{function_totals['reconstruction']/n:.3f}",
                           coef_mse=f"{function_totals['fm']/n:.3f}")
            if sfm_space and getattr(model, "intent_mode_count", 0):
                postfix["intent"] = f"{function_totals['intent']/n:.3f}"
            if sfm_space and getattr(model, "vlm_feature_dim", 0):
                postfix["vlm_gate"] = f"{model.sfm_vlm_gate.detach().tanh().item():.3f}"
        elif function_space:
            postfix.update(
                func_rec=f"{function_totals['reconstruction']/n:.3f}",
                func_fm=f"{function_totals['fm']/n:.3f}",
            )
        pbar.set_postfix(postfix)

    if best_state is not None:
        ema.load_state_dict(best_state)
    return ema.shadow


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, data, stats, *, K: int = 20, steps: int = 3, batch_size: int = 64,
             solver: str = "euler", lin_poly_p: int = 5, lin_poly_long_step: int = 1000,
             tied_noise: bool = False, compute_kde_nll: bool = False,
             motion_metrics=None):
    """Best-of-K minADE / minFDE + CRPS.

    Works for both A=1 (ETH-UCY, SDD) and A>1 (NBA) thanks to the unified
    ``data`` schema in :mod:`lr_sfm.data`. CRPS = meanADE - 0.5 * APD_ade is
    used as the training-time best-checkpoint selection criterion (it rewards
    accurate-and-diverse predictions, not just the single best hypothesis).
    """
    rng_state = _snapshot_rng()
    try:
        set_seed(42)
        return _evaluate_inner(
            model, data, stats, K=K, steps=steps, batch_size=batch_size,
            solver=solver, lin_poly_p=lin_poly_p,
            lin_poly_long_step=lin_poly_long_step, tied_noise=tied_noise,
            compute_kde_nll=compute_kde_nll, motion_metrics=motion_metrics,
        )
    finally:
        _restore_rng(rng_state)


def _evaluate_inner(model, data, stats, *, K, steps, batch_size,
                    solver, lin_poly_p, lin_poly_long_step, tied_noise,
                    compute_kde_nll, motion_metrics=None):
    model.eval()

    test_obs      = data["test_obs"]
    test_pred     = data["test_pred"]
    test_nbr_obs  = data["test_nbr_obs"]
    test_nbr_mask = data["test_nbr_mask"]
    test_walls = data.get("test_wall_segments")
    test_wall_mask = data.get("test_wall_mask")
    test_rot_inv  = data.get("test_rot_inv")
    test_scale    = data.get("test_scale")
    test_last_obs = data["test_last_obs"]
    recover_mode  = data.get("test_recover_mode", "relative_last")
    N = len(test_obs)

    mn, mx = stats["minmax_min"], stats["minmax_max"]
    L = model.L
    coord_space = getattr(model, "space", "dct") == "coord"
    spline_space = getattr(model, "space", "dct") == "spline"
    function_space = getattr(model, "space", "dct") in FUNCTION_SPACES
    if coord_space or spline_space or function_space:
        train_dct_mean_high = dct_high_linear_weight = dct_full_frames = None
    else:
        train_dct_mean_high, dct_high_linear_weight, dct_full_frames = _dct_padding(
            stats, L, test_obs.device,
        )
    test_scene_map = data.get("test_scene_map")

    all_min_ade, all_min_fde, all_mean_ade, all_apd, all_kde_nll = [], [], [], [], []
    all_top1_ade, all_top1_fde = [], []
    bucket_sum = {"static<0.5m": 0.0, "slow0.5-2m": 0.0, "mid2-4m": 0.0, "fast>=4m": 0.0}
    bucket_cnt = {"static<0.5m": 0, "slow0.5-2m": 0, "mid2-4m": 0, "fast>=4m": 0}
    horizon_errs = []
    if motion_metrics is not None:
        dt, accel_limit, yaw_limit, coverage_radius = motion_metrics
        if model.A != 1 or min(motion_metrics) <= 0:
            raise ValueError("Motion metrics require A=1 and positive thresholds and dt")
        motion_counts = torch.zeros(5, device=test_obs.device, dtype=torch.long)
        coefficient_batches = []
        dpsf_parameters = []
        dpsf_strengths = []
    for s in range(0, N, batch_size):
        e = s + batch_size
        obs   = test_obs[s:e]
        fut   = test_pred[s:e]
        nbr   = test_nbr_obs[s:e] if test_nbr_obs is not None else None
        nbrm  = test_nbr_mask[s:e] if test_nbr_mask is not None else None
        last  = test_last_obs[s:e]
        scene = _scene_batch(test_scene_map, slice(s, e), obs.device)
        walls = test_walls[s:e] if test_walls is not None else None
        wall_mask = test_wall_mask[s:e] if test_wall_mask is not None else None
        B = obs.shape[0]

        samp, cls_logits = model.sample(
            obs, K=K, steps=steps,
            neighbor_obs=nbr, neighbor_mask=nbrm,
            scene_heatmap=scene,
            wall_segments=walls, wall_mask=wall_mask,
            vlm_environment=vlm_batch(data, "test", slice(s, e), obs.device),
            solver=solver,
            lin_poly_p=lin_poly_p,
            lin_poly_long_step=lin_poly_long_step,
            tied_noise=tied_noise,
            dct_min=mn,
            dct_max=mx,
        )
        # samp: [B, K, out_dim] (A=1) or [B, K, A, out_dim]
        if samp.dim() == 4:                                   # multi-agent (NBA)
            A = samp.shape[2]
            BKA = B * K * A
            coarse = samp.reshape(BKA, L, 2)
            coarse = (coarse + 1.0) / 2.0 * (mx[:L] - mn[:L]) + mn[:L]
            if coord_space:
                pred_rel = coarse.reshape(B, K, A, L, 2)
                T = L
            else:
                full = model.compose_full_dct(
                    coarse,
                    mean_high=train_dct_mean_high,
                    linear_weight=dct_high_linear_weight,
                    full_frames=dct_full_frames,
                )
                T = model.pred_len if spline_space else full.shape[1]
                pred_rel = model.basis_decode(full).reshape(B, K, A, T, 2)
            pred = pred_rel + last[:, None]                   # [B, K, A, T, 2]
            err = (pred - fut[:, None]).norm(dim=-1)          # [B, K, A, T]
            ade_per_k = err.mean(-1)                          # [B, K, A]
            min_ade = ade_per_k.min(1)[0].mean(-1)            # [B], avg over agents
            min_fde = err[..., -1].min(1)[0].mean(-1)
            mean_ade = ade_per_k.mean(1).mean(-1)             # [B]
            # APD: pairwise distance between K hypotheses, averaged over time
            diff = pred.unsqueeze(2) - pred.unsqueeze(1)      # [B, K, K, A, T, 2]
            pd = diff.norm(dim=-1).mean(dim=-1)               # [B, K, K, A]
            eye = torch.eye(K, dtype=torch.bool, device=pred.device)
            apd = pd[:, ~eye].reshape(B, K * (K - 1), A).mean(dim=(1, 2))   # [B]
            if compute_kde_nll:
                kde_nll = _kde_nll_batch(
                    pred.permute(0, 2, 1, 3, 4).reshape(B * A, K, T, 2),
                    fut.reshape(B * A, T, 2),
                ).reshape(B, A).mean(dim=1)
        else:                                                  # A=1
            if function_space:
                if motion_metrics is not None and model.space == "dpsf_function":
                    pred_rel, interactions = model.dpsf_decoder.decode(
                        obs, samp, neighbor_obs=nbr, neighbor_mask=nbrm, return_interactions=True,
                        wall_segments=walls, wall_mask=wall_mask,
                    )
                    goal, speed, response_time, _ = model.dpsf_decoder.parameters_from_samples(samp)
                    dpsf_parameters.append(torch.cat([goal, speed, response_time], dim=-1).float().cpu())
                    dpsf_strengths.append(interactions["strength"][interactions["active"]].float().cpu())
                else:
                    pred_rel = model.decode_function(
                        obs, samp, neighbor_obs=nbr, neighbor_mask=nbrm,
                        wall_segments=walls, wall_mask=wall_mask,
                    )
                if motion_metrics is not None and model.space in ("kinematic_function", "sfm_function"):
                    coefficient_batches.append(model.function_coefficients(samp).float().cpu())
            else:
                coarse = samp.reshape(B * K, L, 2)
                coarse = (coarse + 1.0) / 2.0 * (mx[:L] - mn[:L]) + mn[:L]
                if coord_space:
                    pred_rel = coarse.reshape(B, K, L, 2)  # 坐标空间，无需 idct
                else:
                    full = model.compose_full_dct(
                        coarse,
                        mean_high=train_dct_mean_high,
                        linear_weight=dct_high_linear_weight,
                        full_frames=dct_full_frames,
                    )
                    T = model.pred_len if spline_space else full.shape[1]
                    pred_rel = model.basis_decode(full).reshape(B, K, T, 2)  # in rotated frame
            if test_scale is not None:
                scale = test_scale[s:e].to(pred_rel.device).view(B, 1, 1, 1)
                if recover_mode == "scaled_absolute":
                    first = pred_rel[:, :, :1, :]
                    pred_rel = (pred_rel - first) * scale + first
                else:
                    pred_rel = pred_rel * scale
            if test_rot_inv is not None:
                rot_inv = test_rot_inv[s:e]
                pred_rel = torch.einsum("bktc,bcd->bktd", pred_rel, rot_inv)
            pred = pred_rel + last.unsqueeze(1)
            err = (pred - fut.unsqueeze(1)).norm(dim=-1)      # [B, K, T]
            ade_per_k = err.mean(-1)                          # [B, K]
            if motion_metrics is not None:
                path = torch.cat([last.unsqueeze(1).expand(-1, K, -1, -1), pred], dim=-2)
                velocity = torch.diff(path, dim=-2) / dt
                speed = velocity.norm(dim=-1)
                acceleration = torch.diff(speed, dim=-1).abs() / dt
                first, second = velocity[..., :-1, :], velocity[..., 1:, :]
                cross = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
                yaw_rate = torch.atan2(cross, (first * second).sum(-1)).abs() / dt
                moving = (speed[..., :-1] > 0.05) & (speed[..., 1:] > 0.05)
                motion_counts += torch.stack([
                    (err[..., -1].min(1).values <= coverage_radius).sum(),
                    (acceleration > accel_limit).sum(),
                    acceleration.new_tensor(acceleration.numel(), dtype=torch.long),
                    ((yaw_rate > yaw_limit) & moving).sum(),
                    moving.sum(),
                ])
            min_ade = ade_per_k.min(1)[0]
            min_fde = err[..., -1].min(1)[0]
            mean_ade = ade_per_k.mean(1)
            disp = fut[:, -1].norm(dim=-1)
            best_idx = ade_per_k.argmin(dim=1)
            rows = torch.arange(B, device=err.device)
            horizon_errs.append(err[rows, best_idx].detach().cpu())
            for name, lo, hi in (
                ("static<0.5m", 0.0, 0.5),
                ("slow0.5-2m", 0.5, 2.0),
                ("mid2-4m", 2.0, 4.0),
                ("fast>=4m", 4.0, float("inf")),
            ):
                sel = (disp >= lo) & (disp < hi)
                if sel.any():
                    bucket_sum[name] += float(min_ade[sel].sum())
                    bucket_cnt[name] += int(sel.sum())
            diff = pred.unsqueeze(2) - pred.unsqueeze(1)      # [B, K, K, T, 2]
            pd = diff.norm(dim=-1).mean(dim=-1)               # [B, K, K]
            eye = torch.eye(K, dtype=torch.bool, device=pred.device)
            apd = pd[:, ~eye].reshape(B, K * (K - 1)).mean(dim=1)
            if compute_kde_nll:
                kde_nll = _kde_nll_batch(pred, fut)

        if cls_logits is not None:
            if pred.dim() == 4:
                top1 = cls_logits.argmax(dim=1)
                rows = torch.arange(B, device=pred.device)
                top1_pred = pred[rows, top1]
                top1_err = (top1_pred - fut).norm(dim=-1)
                top1_ade = top1_err.mean(-1).mean().item()
                top1_fde = top1_err[..., -1].mean().item()
            else:
                top1 = cls_logits.argmax(dim=1)
                gather = top1[:, None, :, None, None].expand(
                    -1, 1, -1, pred.shape[3], 2
                )
                top1_pred = pred.gather(1, gather).squeeze(1)
                top1_err = (top1_pred - fut).norm(dim=-1)
                top1_ade = top1_err.mean(-1).mean().item()
                top1_fde = top1_err[..., -1].mean().item()
            all_top1_ade.append(top1_ade)
            all_top1_fde.append(top1_fde)

        all_min_ade.append(min_ade)
        all_min_fde.append(min_fde)
        all_mean_ade.append(mean_ade)
        all_apd.append(apd)
        if compute_kde_nll:
            all_kde_nll.append(kde_nll)

    mean_ade_all = torch.cat(all_mean_ade).mean().item()
    apd_all      = torch.cat(all_apd).mean().item()
    out = {
        "minADE":  torch.cat(all_min_ade).mean().item(),
        "minFDE":  torch.cat(all_min_fde).mean().item(),
        "meanADE": mean_ade_all,
        "APD":     apd_all,
        "CRPS":    mean_ade_all - 0.5 * apd_all,
    }
    if horizon_errs:
        out["horizonADE"] = torch.cat(horizon_errs).mean(dim=0).tolist()
    out["buckets"] = {
        name: (bucket_sum[name] / bucket_cnt[name] if bucket_cnt[name] else float("nan"),
               bucket_cnt[name])
        for name in bucket_sum
    }
    if all_top1_ade:
        out["top1ADE"] = float(
            torch.tensor(all_top1_ade).mean().item()
        )
        out["top1FDE"] = float(
            torch.tensor(all_top1_fde).mean().item()
        )
    if compute_kde_nll:
        out["KDE_NLL"] = torch.cat(all_kde_nll).mean().item()
    if motion_metrics is not None:
        covered, accel_bad, accel_count, yaw_bad, yaw_count = motion_counts.tolist()
        out["endpointCoverage"] = covered / N
        out["accelViolation"] = accel_bad / accel_count if accel_count else float("nan")
        out["yawViolation"] = yaw_bad / yaw_count if yaw_count else float("nan")
        if dpsf_parameters:
            parameters = torch.cat(dpsf_parameters).flatten(0, 1)
            quantiles = torch.quantile(parameters, parameters.new_tensor([0.05, 0.5, 0.95]), dim=0)
            out["dpsfParameterQuantiles"] = {
                name: quantiles[:, index].tolist()
                for index, name in enumerate(("goal_x", "goal_y", "desired_speed", "tau"))
            }
            strengths = torch.cat(dpsf_strengths)
            out["dpsfActivePairSteps"] = strengths.numel()
            if strengths.numel() > 0:
                levels = strengths.new_tensor([0.05, 0.5, 0.95])
                out["dpsfParameterQuantiles"]["active_pair_strength"] = torch.quantile(strengths, levels).tolist()
        if coefficient_batches:
            coefficients = torch.cat(coefficient_batches)
            if model.space == "sfm_function":
                groups = {"desired_velocity": coefficients}
            else:
                groups = {"base": coefficients[..., :model.L, :]}
            if model.space == "kinematic_function" and model.function.decoder.residual_knots:
                groups["residual"] = coefficients[..., model.L:, :]
            levels = torch.tensor([0.05, 0.5, 0.95])
            out["functionCoefficientQuantiles"] = {
                name: torch.quantile(group.flatten(0, -2), levels, dim=0).tolist()
                for name, group in groups.items()
            }
    return out
