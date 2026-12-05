"""Evaluate a trained LR-SFM checkpoint with a YAML config.

Examples:
    # Standard best-of-K minADE / minFDE (default K=20, 3 Euler steps)
    python scripts/evaluate.py --config config/ethucy_eth.yaml --ckpt ckpt/ethucy/eth.pt

    # Override sampling steps
    python scripts/evaluate.py --config config/sdd.yaml --ckpt ckpt/sdd.pt --steps 5

    # Diversity metrics (KDE-NLL)
    python scripts/evaluate.py --config config/nba.yaml --ckpt ckpt/nba.pt --kde-nll
"""
import argparse
import os
import sys
from dataclasses import replace

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lr_sfm import LRSFM, prepare_ethucy, prepare_sdd, prepare_nba, evaluate
from lr_sfm.configs import load_config
from lr_sfm.dct import device, set_seed, set_time_basis
from lr_sfm.implicit import FUNCTION_SPACES, checkpoint_function_space, implicit_geometry_from_state
from lr_sfm.sfm import sfm_geometry_from_state
from lr_sfm.dpsf import dpsf_geometry_from_state
from lr_sfm.environment import wall_options_from_state
from lr_sfm.vlm import vlm_options_from_state, check_vlm_cache
from lr_sfm.kinematic import (
    add_function_arguments, function_options, function_config_from_state,
)


def _prepare(cfg, data_root, function_model, wall_geometry=None, vlm_features=None):
    load_scene = cfg.use_scene and function_model != "gait"
    if cfg.dataset == "ethucy":
        return prepare_ethucy(test_scene=cfg.scene, data_root=data_root,
                              wall_geometry=wall_geometry,
                              vlm_features=vlm_features,
                              padding=cfg.padding,
                              obs_input_dim=cfg.obs_input_dim,
                              load_scene_heatmap=load_scene,
                              scene_grid=cfg.scene_grid)
    if cfg.dataset == "sdd":
        return prepare_sdd(data_root=data_root,
                           wall_geometry=wall_geometry,
                           vlm_features=vlm_features,
                           padding=cfg.padding,
                           obs_input_dim=cfg.obs_input_dim,
                           load_scene_heatmap=load_scene,
                           scene_grid=cfg.scene_grid)
    if cfg.dataset == "nba":
        return prepare_nba(data_root=os.path.join(data_root, "nba"), padding=cfg.padding)
    raise ValueError(f"Unknown dataset: {cfg.dataset}")


def _load_checkpoint_state(path):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    return ckpt.get("ema", ckpt)


def _infer_checkpoint_k(state, fallback):
    query_weight = state.get("motion_query_emb.weight")
    if query_weight is None:
        return fallback
    return int(query_weight.shape[0])


def _apply_cli_overrides(cfg, overrides):
    if not overrides:
        return cfg
    data = cfg.__dict__.copy()
    valid = set(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got: {item}")
        key, raw = item.split("=", 1)
        if key not in valid:
            raise ValueError(f"Unknown config field in --set: {key}")
        data[key] = yaml.safe_load(raw)
    return replace(cfg, **data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--wall-geometry", default=None,
                        help="world-coordinate wall JSON used for the wall-conditioned checkpoint")
    parser.add_argument("--vlm-features", default=None,
                        help="spatial scene feature cache for the VLM-conditioned checkpoint")
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--solver", choices=["euler", "lin_poly"], default="euler")
    parser.add_argument("--lin-poly-p", type=int, default=5)
    parser.add_argument("--lin-poly-long-step", type=int, default=1000)
    noise_group = parser.add_mutually_exclusive_group()
    noise_group.add_argument("--untied-noise", dest="tied_noise", action="store_false",
                             help="sample hypotheses from independent initial noise (default)")
    noise_group.add_argument("--tied-noise", dest="tied_noise", action="store_true",
                             help="share initial noise for an explicit ablation")
    parser.set_defaults(tied_noise=False)
    parser.add_argument("--kde-nll", action="store_true",
                        help="also compute KDE-NLL over K samples")
    parser.add_argument("--motion-metrics", action="store_true",
                        help="report endpoint coverage and finite-difference control violations")
    parser.add_argument("--coverage-radius", type=float, default=0.5)
    parser.add_argument("--metric-dt", type=float, default=0.4)
    parser.add_argument("--metric-accel-limit", type=float, default=6.0)
    parser.add_argument("--metric-yaw-limit", type=float, default=1.5)
    parser.add_argument("--data-root", default="data/pedestrian")
    parser.add_argument(
        "--prior-mode",
        choices=["function", "zero", "noise"],
        default="noise",
    )
    parser.add_argument("--multi-prior", type=int, default=1)
    parser.add_argument(
        "--function-mixture", type=int, default=-1,
        help="-1 auto-detects from the checkpoint; 0/1 override",
    )
    parser.add_argument(
        "--function-model",
        choices=["auto", "gait", "dspigcn", "legacy"],
        default="auto",
        help="auto detects the function prior from the checkpoint",
    )
    parser.add_argument("--polynomial-order", type=int, default=None)
    parser.add_argument("--pinn-hidden", type=int, default=None)
    parser.add_argument("--pinn-layers", type=int, default=None)
    parser.add_argument("--gait-dt", type=float, default=None)
    parser.add_argument("--learned-basis", type=int, default=0,
                        help="1 uses a learnable orthogonal basis (auto-detected from ckpt)")
    parser.add_argument("--anchors", default=None,
                        help="path to the anchor bank used when the ckpt was trained")
    parser.add_argument("--learnable-anchor-scale", type=int, default=0)
    parser.add_argument("--learnable-anchors", type=int, default=0)
    parser.add_argument("--high-head", type=int, default=0)
    parser.add_argument("--high-weight", type=float, default=0.3)
    parser.add_argument("--high-curv-weight", type=float, default=0.0)
    parser.add_argument("--high-hidden", type=int, default=64)
    parser.add_argument("--prior-length-gains", default="1.0",
                        help="comma-separated length scales used in training, e.g. 0.35,0.6,1.0,1.5")
    parser.add_argument(
        "--space", choices=["auto", "dct", "coord", "spline", *FUNCTION_SPACES], default="auto",
        help="建模空间：dct=低秩谱，coord=直接坐标，spline=局部B样条",
    )
    parser.add_argument("--basis", default=None,
                        help="path to a PCA time basis (must match training)")
    parser.add_argument("--set", dest="overrides", action="append", default=["padding=linear"],
                        help="override config field, e.g. --set use_scene=false")
    add_function_arguments(parser)
    args = parser.parse_args()

    set_seed(42)
    cfg = _apply_cli_overrides(load_config(args.config), args.overrides)
    name = f"{cfg.dataset}-{cfg.scene}" if cfg.scene else cfg.dataset

    state = _load_checkpoint_state(args.ckpt)
    wall_options = wall_options_from_state(state)
    vlm_options = vlm_options_from_state(state)
    if bool(vlm_options["vlm_feature_dim"]) != (args.vlm_features is not None):
        parser.error("VLM-conditioned checkpoints require --vlm-features; other checkpoints omit it")
    if wall_options["wall_environment"] != (args.wall_geometry is not None):
        parser.error("Wall-conditioned checkpoints require --wall-geometry; other checkpoints omit it")
    saved_function = function_config_from_state(state)
    saved_space = checkpoint_function_space(state)
    if args.space == "auto":
        args.space = saved_space or "dct"
    elif (args.space in FUNCTION_SPACES or saved_space) and args.space != saved_space:
        parser.error("Selected prediction space does not match the function checkpoint")
    function_kwargs = {}
    if args.space == "kinematic_function":
        if cfg.A != 1 or cfg.obs_len != saved_function["obs_len"] or args.prior_mode != "noise":
            parser.error("Function checkpoint requires matching ego history and --prior-mode noise")
        if args.basis or args.learned_basis or args.anchors or args.high_head:
            parser.error("Function checkpoint does not use DCT basis overrides, anchors, or a high-mode head")
        function_kwargs = function_options(cfg, args, state)
    elif args.space == "implicit_function":
        if cfg.A != 1 or args.prior_mode != "noise":
            parser.error("Implicit function checkpoint requires A=1 and --prior-mode noise")
        if args.basis or args.learned_basis or args.anchors or args.high_head:
            parser.error("Implicit function checkpoint does not use DCT extras or anchors")
        implicit_frames, implicit_hidden, implicit_dt = implicit_geometry_from_state(state)
        function_kwargs = {"function_hidden": implicit_hidden, "function_dt": implicit_dt}
    elif args.space == "sfm_function":
        if cfg.A != 1 or args.prior_mode != "noise":
            parser.error("SFM function checkpoint requires A=1 and --prior-mode noise")
        if args.basis or args.learned_basis or args.anchors or args.high_head:
            parser.error("SFM function checkpoint does not use DCT decoding extras or anchors")
        sfm_frames, knots, dt, tau = sfm_geometry_from_state(state)
        intent_weight = state.get("intent_mode_emb.weight")
        function_kwargs = {
            "sfm_knots": knots, "function_dt": dt, "sfm_tau": tau,
            "intent_modes": int(intent_weight.shape[0]) if intent_weight is not None else 0,
        }
        function_kwargs.update(vlm_options)
    elif args.space == "dpsf_function":
        if cfg.A != 1 or args.prior_mode != "noise":
            parser.error("DPSF function checkpoint requires A=1 and --prior-mode noise")
        if args.basis or args.learned_basis or args.anchors or args.high_head:
            parser.error("DPSF function checkpoint does not use DCT decoding extras or anchors")
        dpsf_frames, dt, max_neighbors = dpsf_geometry_from_state(state)
        function_kwargs = {"function_dt": dt, "dpsf_max_neighbors": max_neighbors}
        function_kwargs.update(wall_options)
        function_kwargs.update(vlm_options)
    learned_basis = int(args.learned_basis or ("basis_param" in state))
    function_mixture = (
        int("prior.mode_embedding" in state)
        if args.function_mixture < 0
        else args.function_mixture
    )
    if "prior.control_head.0.weight" in state:
        function_model = "gait"
    elif "prior.pinn.coefficient_head.0.weight" in state:
        function_model = "dspigcn"
    else:
        function_model = "legacy"
    if args.function_model != "auto":
        function_model = args.function_model
    if function_kwargs:
        function_model = "gait"
    model_K = _infer_checkpoint_k(state, args.K)
    if args.K > model_K:
        raise ValueError(f"--K {args.K} exceeds checkpoint capacity K={model_K}")

    if getattr(args, "basis", None):
        ckpt = torch.load(args.basis, map_location="cpu")
        basis = ckpt["basis"] if isinstance(ckpt, dict) else ckpt
        set_time_basis(basis)
        print(f"loaded time basis: {args.basis}  shape={tuple(basis.shape)}", flush=True)

    data, stats = _prepare(cfg, args.data_root, function_model, args.wall_geometry, args.vlm_features)
    check_vlm_cache(data, vlm_options)
    if saved_function and data["train_dct_norm"].shape[-2] != saved_function["pred_len"]:
        raise ValueError("Checkpoint function horizon does not match the prepared target length")
    if args.space == "implicit_function" and data["train_dct_norm"].shape[-2] != implicit_frames:
        raise ValueError("Implicit checkpoint horizon does not match the prepared target length")
    if args.space == "sfm_function" and data["train_dct_norm"].shape[-2] != sfm_frames:
        raise ValueError("SFM checkpoint horizon does not match the prepared target length")
    if args.space == "dpsf_function" and data["train_dct_norm"].shape[-2] != dpsf_frames:
        raise ValueError("DPSF checkpoint horizon does not match the prepared target length")

    if args.space == "coord":
        # 坐标空间：min/max 用训练集未来坐标范围，与训练时一致
        fut = data["train_pred_rel"].float()
        T = fut.shape[-2]
        flat = fut.reshape(-1, 2)
        mn, mx = flat.amin(dim=0), flat.amax(dim=0)
        stats["minmax_min"] = mn[None].expand(T, 2).contiguous()
        stats["minmax_max"] = mx[None].expand(T, 2).contiguous()

    out_modes = saved_function.get("function_knots", cfg.L)
    margins = cfg.ctr_init_margins
    anchors = None
    if args.anchors is not None and args.prior_mode != "noise":
        anchor_ckpt = torch.load(args.anchors, map_location="cpu")
        anchors = anchor_ckpt["anchors"] if isinstance(anchor_ckpt, dict) else anchor_ckpt
    # 从 checkpoint 自动推断辅助头是否存在及其宽度
    aux_head = int(getattr(cfg, "aux_head", 0))
    aux_hidden = int(getattr(cfg, "aux_hidden", 128))
    if "aux_head.0.weight" in state:
        aux_head = 1
        aux_hidden = int(state["aux_head.0.weight"].shape[0])
    model = LRSFM(
        ctr_init_margins=margins,
        L=out_modes, K=model_K, A=cfg.A,
        obs_len=cfg.obs_len, obs_input_dim=cfg.obs_input_dim,
        d_model=cfg.d_model,
        enc_nhead=cfg.enc_nhead, enc_layers=cfg.enc_layers,
        social_nhead=cfg.social_nhead, social_layers=cfg.social_layers,
        decoder_blocks=cfg.decoder_blocks, decoder_nhead=cfg.decoder_nhead,
        encoder_type=cfg.encoder_type,
        cls_weight=cfg.cls_weight,
        use_scene=cfg.use_scene,
        scene_grid=cfg.scene_grid,
        social_fusion=cfg.social_fusion,
        prior_neighbors=cfg.prior_neighbors,
        anchor_speed_scale=cfg.anchor_speed_scale,
        anchor_func=cfg.anchor_func,
        compat_decoder=(cfg.encoder_type == "trajectory"),
        prior_mode=args.prior_mode,
        multi_prior=bool(args.multi_prior),
        function_mixture=bool(function_mixture),
        function_model=function_model,
        polynomial_order=(
            getattr(cfg, "polynomial_order", 4)
            if args.polynomial_order is None
            else args.polynomial_order
        ),
        pinn_hidden=(
            getattr(cfg, "pinn_hidden", 64)
            if args.pinn_hidden is None
            else args.pinn_hidden
        ),
        pinn_layers=(
            getattr(cfg, "pinn_layers", 4)
            if args.pinn_layers is None
            else args.pinn_layers
        ),
        gait_dt=(
            getattr(cfg, "gait_dt", 0.4)
            if args.gait_dt is None
            else args.gait_dt
        ),
        anchors=anchors,
        learnable_anchor_scale=args.learnable_anchor_scale,
        learnable_anchors=args.learnable_anchors,
        high_head=args.high_head,
        high_weight=args.high_weight,
        high_curv_weight=args.high_curv_weight,
        high_hidden=args.high_hidden,
        aux_head=aux_head,
        aux_hidden=aux_hidden,
        space=args.space,
        pred_len=int(data["train_dct_norm"].shape[-2]),
        **function_kwargs,
        learned_basis=(
            0 if args.space in ("coord", "spline", *FUNCTION_SPACES) else learned_basis
        ),
        prior_length_gains=tuple(
            float(x) for x in args.prior_length_gains.split(",") if x.strip()
        ),
    ).to(device)

    if args.space == "spline":
        with torch.no_grad():
            fut = data["train_pred_rel"].float()
            flat = fut.reshape(-1, fut.shape[-2], 2)
            coeff = model.basis_encode(flat)
            stats["minmax_min"] = coeff.amin(dim=0)
            stats["minmax_max"] = coeff.amax(dim=0)
            stats["train_dct_mean"] = coeff.mean(dim=0)
            stats["train_dct_full"] = coeff

    missing, unexpected = model.load_state_dict(state, strict=False)
    if [k for k in missing if k != "prior.length_scale"] or unexpected:
        raise RuntimeError(
            f"checkpoint mismatch: missing={missing} unexpected={unexpected}"
        )

    if getattr(model, "learned_basis", False):
        # 可学习基下用训练集未来轨迹重新统计归一化/高模填充所需的系数
        fut = data.get("train_pred_rel")
        if fut is None:
            raise ValueError("learned_basis model requires data['train_pred_rel']")
        with torch.no_grad():
            flat = fut.to(device).reshape(-1, fut.shape[-2], 2)
            coeff = model.basis_encode(flat)
            stats["minmax_min"] = coeff.amin(dim=0)
            stats["minmax_max"] = coeff.amax(dim=0)
            stats["train_dct_mean"] = coeff.mean(dim=0)
            stats["train_dct_full"] = coeff
            stats.pop(f"dct_high_linear_weight_L{model.L}", None)

    res = evaluate(
        model, data, stats, K=args.K, steps=args.steps,
        solver=args.solver,
        lin_poly_p=args.lin_poly_p,
        lin_poly_long_step=args.lin_poly_long_step,
        tied_noise=args.tied_noise,
        compute_kde_nll=args.kde_nll,
        motion_metrics=(
            args.metric_dt, args.metric_accel_limit, args.metric_yaw_limit,
            args.coverage_radius,
        ) if args.motion_metrics else None,
    )
    bar = "─" * 44
    print(f"\n  ╭{bar}╮")
    print(f"  │  {name:18s}    K={args.K:<3d}   steps={args.steps:<3d}   │")
    noise = "tied" if args.tied_noise else "untied"
    print(f"  │  solver={args.solver:12s} noise={noise:6s}          │")
    print(f"  ├{bar}┤")
    print(f"  │      minADE  {res['minADE']:>7.4f}    minFDE  {res['minFDE']:>7.4f}    │")
    print(f"  │      APD     {res['APD']:>7.4f}    CRPS    {res['CRPS']:>7.4f}    │")
    if args.kde_nll:
        print(f"  │      KDE-NLL {res['KDE_NLL']:>7.4f}    meanADE {res['meanADE']:>7.4f}    │")
    print(f"  ╰{bar}╯\n")

    buckets = res.get("buckets") or {}
    if buckets:
        print("  displacement buckets (future endpoint distance):")
        for name, (ade, n) in buckets.items():
            print(f"    {name:12s} n={n:<5d} minADE={ade:.4f}")
        print()

    horizon = res.get("horizonADE")
    if horizon:
        print("  per-frame error of the best hypothesis:")
        print("    " + " ".join(f"{v:.3f}" for v in horizon))
        steps = [horizon[i] - horizon[i - 1] for i in range(1, len(horizon))]
        print("    per-frame increments:")
        print("    " + " ".join(f"{v:+.3f}" for v in steps))
        print()

    angles = res.get("angleBuckets") or {}
    if angles:
        print("  turn-angle buckets (history vs future direction):")
        for name, (ade, n) in angles.items():
            print(f"    {name:12s} n={n:<5d} minADE={ade:.4f}")
        print()

    horizon = res.get("horizonADE")
    if horizon:
        print("  per-frame error of the best hypothesis:")
        print("    " + " ".join(f"{v:.3f}" for v in horizon))
        steps = [horizon[i] - horizon[i - 1] for i in range(1, len(horizon))]
        print("    per-frame increments:")
        print("    " + " ".join(f"{v:+.3f}" for v in steps))
        print()

    if args.motion_metrics:
        print(f"Endpoint coverage: {res['endpointCoverage']:.2%}")
        print(f"Acceleration violation: {res['accelViolation']:.2%}")
        print(f"Yaw-rate violation: {res['yawViolation']:.2%}")
        for group, quantiles in res.get("functionCoefficientQuantiles", {}).items():
            print(f"{group} coefficient p05/p50/p95 (rows): {quantiles}")
        for parameter, quantiles in res.get("dpsfParameterQuantiles", {}).items():
            print(f"{parameter} p05/p50/p95: {quantiles}")
        if "dpsfActivePairSteps" in res:
            print(f"Active pair-time strengths: {res['dpsfActivePairSteps']}")


if __name__ == "__main__":
    main()
