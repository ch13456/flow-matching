"""Train LR-SFM from a YAML config.

Examples:
    python scripts/train.py --config config/ethucy_eth.yaml
    python scripts/train.py --config config/sdd.yaml
    python scripts/train.py --config config/nba.yaml
"""
import argparse
import os
import sys
from dataclasses import replace

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lr_sfm import LRSFM, prepare_ethucy, prepare_sdd, prepare_sdd_nsp, prepare_nba, train, evaluate
from lr_sfm.configs import load_config
from lr_sfm.dct import device, set_seed, set_time_basis
from lr_sfm.implicit import FUNCTION_SPACES
from lr_sfm.kinematic import add_function_arguments, function_options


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
    if cfg.dataset == "sdd_nsp":
        return prepare_sdd_nsp(data_root=data_root,
                               padding=cfg.padding,
                               obs_input_dim=cfg.obs_input_dim)
    if cfg.dataset == "nba":
        return prepare_nba(data_root=os.path.join(data_root, "nba"), padding=cfg.padding)
    raise ValueError(f"Unknown dataset: {cfg.dataset}")


def _save_path(cfg, ckpt_dir):
    if cfg.dataset == "ethucy":
        return os.path.join(ckpt_dir, "ethucy", f"{cfg.scene}.pt")
    return os.path.join(ckpt_dir, f"{cfg.dataset}.pt")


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


def _std_init_margins(cfg, data, out_modes):
    if cfg.sdl_margin_from_std_scale <= 0:
        return cfg.ctr_init_margins

    train_modes = data["train_dct_norm"]
    if train_modes.dim() == 4:
        train_modes = train_modes[:, :, :out_modes, :]
    else:
        train_modes = train_modes[:, None, :out_modes, :]
    std = train_modes.std(dim=(0, 1, 3), unbiased=False).clamp_min(1e-4)
    return (std * float(cfg.sdl_margin_from_std_scale)).detach().cpu().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--epochs", type=int, default=None, help="override cfg.epochs")
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--steps", type=int, default=3,
                        help="Euler steps used for training-time evaluation (best-ckpt selection)")
    parser.add_argument("--eval-every", type=int, default=1,
                        help="Evaluate every N epochs during training")
    parser.add_argument("--solver", choices=["euler", "lin_poly"], default="euler")
    parser.add_argument("--lin-poly-p", type=int, default=5)
    parser.add_argument("--lin-poly-long-step", type=int, default=1000)
    noise_group = parser.add_mutually_exclusive_group()
    noise_group.add_argument("--untied-noise", dest="tied_noise", action="store_false",
                             help="use independent initial noise during evaluation/selection (default)")
    noise_group.add_argument("--tied-noise", dest="tied_noise", action="store_true",
                             help="share initial noise during evaluation/selection for an explicit ablation")
    parser.set_defaults(tied_noise=False)
    parser.add_argument("--selection-metric", choices=["ade", "fde", "ade_fde"], default="ade",
                        help="metric used for training-time best checkpoint selection")
    parser.add_argument("--data-root", default="data/pedestrian")
    parser.add_argument("--ckpt-dir", default="ckpt")
    parser.add_argument("--init-ckpt", default=None,
                        help="optional checkpoint to initialize model weights from")
    parser.add_argument("--denoiser-ckpt", default=None,
                        help="stage-1 denoiser checkpoint used to warm-start stage 2")
    parser.add_argument("--freeze-denoiser", type=int, default=0,
                        help="1 freezes the warm-started denoiser; 0 keeps training it")
    parser.add_argument("--prior-noise", type=float, default=0.1)
    parser.add_argument(
        "--prior-mode",
        choices=["function", "zero", "noise"],
        default="noise",
    )
    parser.add_argument("--multi-prior", type=int, default=1)
    parser.add_argument(
        "--function-mixture", type=int,
        default=None,
        help="1 returns K history-conditioned, distinct function trajectories",
    )
    parser.add_argument(
        "--function-model",
        choices=["gait", "dspigcn", "legacy"],
        default=None,
        help="gait uses unicycle + periodic gait modulation; dspigcn uses polynomial PINN",
    )
    parser.add_argument("--polynomial-order", type=int, default=None)
    parser.add_argument("--pinn-hidden", type=int, default=None)
    parser.add_argument("--pinn-layers", type=int, default=None)
    parser.add_argument("--gait-dt", type=float, default=None,
                        help="sampling interval in seconds for gait integration")
    parser.add_argument(
        "--kinematic-weight", type=float, default=None,
        help="omega_p for the DSPIGCN physics-consistency loss",
    )
    parser.add_argument("--prior-weight", type=float, default=0.1)
    parser.add_argument("--curvature-gain", type=float, default=1.0)
    parser.add_argument("--curvature-min", type=float, default=0.15)
    parser.add_argument("--curvature-max", type=float, default=8.0)
    parser.add_argument("--denoiser-max-delta", type=float, default=0.15)
    parser.add_argument("--reconstruction-weight", type=float, default=0.5)
    parser.add_argument("--denoise-null-weight", type=float, default=0.05)
    parser.add_argument("--clean-smooth-weight", type=float, default=0.05)
    parser.add_argument(
        "--function-smooth-weight", type=float, default=None,
        help="weight for the second-difference smoothness of the function prior",
    )
    parser.add_argument("--cls-weight", type=float, default=None)
    parser.add_argument(
        "--loss-space", choices=["coeff", "trajectory"],
        default=None,
        help="WTA loss space: retained coefficients or decoded trajectories",
    )
    parser.add_argument(
        "--loss-endpoint-weight", type=float, default=None,
        help="extra weight on final-frame error for trajectory-space WTA",
    )
    parser.add_argument("--scorer-weight", type=float, default=0.2)
    parser.add_argument("--learned-basis", type=int, default=0,
                        help="1 trains a learnable orthogonal time basis instead of fixed DCT")
    parser.add_argument("--prior-bias-weight", type=float, default=0.0,
                        help="penalize batch-mean lateral offset of the priors")
    parser.add_argument("--repulsion-weight", type=float, default=0.0,
                        help="penalize similarity between predicted modes")
    parser.add_argument("--anchors", default=None,
                        help="path to a k-means anchor bank built by scripts/build_anchors.py")
    parser.add_argument("--basis", default=None,
                        help="path to a PCA time basis built by scripts/build_basis.py (替代 DCT)")
    parser.add_argument("--tail-weight", type=float, default=0.0,
                        help="up-weight regression loss for long-distance GT futures")
    parser.add_argument("--learnable-anchor-scale", type=int, default=0,
                        help="1 makes each anchor's length scale learnable")
    parser.add_argument("--learnable-anchors", type=int, default=0,
                        help="1 makes the anchor trajectories learnable (zero-init residual)")
    parser.add_argument("--high-head", type=int, default=0,
                        help="1 predicts truncated high DCT modes from the low modes")
    parser.add_argument("--high-weight", type=float, default=0.3,
                        help="loss weight for the high-mode regression head")
    parser.add_argument("--high-curv-weight", type=float, default=0.0,
                        help="extra weight on high-mode loss for turning samples")
    parser.add_argument("--high-hidden", type=int, default=64,
                        help="hidden width of the high-mode head")
    parser.add_argument(
        "--space", choices=["dct", "coord", "spline", *FUNCTION_SPACES], default="dct",
        help="建模空间：dct=低秩谱，coord=直接坐标，spline=局部B样条控制点",
    )
    parser.add_argument("--prior-length-gains", default="1.0",
                        help="comma-separated length scales for each prior family, e.g. 0.35,0.6,1.0,1.5")
    parser.add_argument("--prior-length-calib", type=int, default=0,
                        help="1 calibrates the global prior length to the training GT scale")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--set", dest="overrides", action="append", default=["padding=linear"],
                        help="override config field, e.g. --set use_scene=false")
    add_function_arguments(parser)
    parser.add_argument("--sfm-knots", type=int, default=None,
                        help="number of desired-velocity spline coefficients per axis")
    parser.add_argument("--sfm-tau", type=float, default=None,
                        help="fixed SFM relaxation time in seconds")
    parser.add_argument("--intent-modes", type=int, default=None,
                        help="number of fold-local SFM endpoint intent modes")
    parser.add_argument("--intent-loss-weight", type=float, default=None,
                        help="weight of the SFM intent classification loss")
    parser.add_argument("--dpsf-max-neighbors", type=int, default=None,
                        help="number of neighbor slots in the pairwise time-dependent DPSF flow")
    parser.add_argument("--wall-geometry", default=None,
                        help="JSON of world-coordinate wall segments keyed by trajectory subset")
    parser.add_argument("--wall-decay", type=float, default=0.3,
                        help="exponential wall-force distance scale in trajectory units")
    parser.add_argument("--vlm-features", default=None,
                        help="spatial CLIP scene feature cache created by encode_environment.py")
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = _apply_cli_overrides(load_config(args.config), args.overrides)
    name = f"{cfg.dataset}-{cfg.scene}" if cfg.scene else cfg.dataset
    function_model = args.function_model or cfg.function_model
    function_kwargs = {}
    if args.wall_geometry and args.space != "dpsf_function":
        parser.error("Wall geometry requires --space dpsf_function")
    if args.vlm_features and args.space not in ("sfm_function", "dpsf_function"):
        parser.error("VLM environment inputs require --space sfm_function or dpsf_function")
    if args.space in FUNCTION_SPACES:
        if cfg.A != 1 or args.prior_mode != "noise":
            parser.error(f"{args.space} requires A=1 and --prior-mode noise")
        if args.basis or args.learned_basis or args.anchors or args.high_head:
            parser.error(f"{args.space} does not use DCT basis overrides, anchors, or a high-mode head")
        function_kwargs = function_options(cfg, args)
        function_model = "gait"  # function spaces do not need the legacy scene heatmap
    if args.space == "sfm_function":
        function_kwargs["sfm_knots"] = cfg.sfm_knots if args.sfm_knots is None else args.sfm_knots
        function_kwargs["sfm_tau"] = cfg.sfm_tau if args.sfm_tau is None else args.sfm_tau
    elif args.space == "dpsf_function":
        function_kwargs["dpsf_max_neighbors"] = (
            cfg.dpsf_max_neighbors if args.dpsf_max_neighbors is None else args.dpsf_max_neighbors
        )
        function_kwargs["wall_environment"] = args.wall_geometry is not None
        function_kwargs["wall_decay"] = args.wall_decay

    if getattr(args, "basis", None):
        ckpt = torch.load(args.basis, map_location="cpu")
        basis = ckpt["basis"] if isinstance(ckpt, dict) else ckpt
        set_time_basis(basis)
        print(f"loaded time basis: {args.basis}  shape={tuple(basis.shape)}", flush=True)

    data, stats = _prepare(cfg, args.data_root, function_model, args.wall_geometry, args.vlm_features)
    if args.vlm_features:
        bank = data["vlm_bank"]
        function_kwargs.update(vlm_feature_dim=bank.feature_dim, vlm_signature=bank.signature)
        print(f"VLM environment: {bank.feature_dim}-dimensional spatial features from {args.vlm_features}", flush=True)
    if args.space == "sfm_function":
        print(
            f"SFM function: {2 * function_kwargs['sfm_knots']}-dimensional Gaussian flow; "
            "time-varying desired velocity, fixed response time; "
            + ("candidate/path-conditioned VLM with a zero-initialized gate" if args.vlm_features else "VLM disabled"),
            flush=True,
        )
    if args.space == "dpsf_function":
        status = f"enabled from {args.wall_geometry}" if args.wall_geometry else "disabled (no --wall-geometry)"
        print(f"Wall environment: {status}", flush=True)

    if args.space == "coord":
        # 坐标空间建模：min/max 改为训练集未来坐标的范围（逐帧复制）
        fut = data["train_pred_rel"].float()
        T = fut.shape[-2]
        flat = fut.reshape(-1, 2)
        mn = flat.amin(dim=0)
        mx = flat.amax(dim=0)
        stats["minmax_min"] = mn[None].expand(T, 2).contiguous()
        stats["minmax_max"] = mx[None].expand(T, 2).contiguous()
        print(
            f"coord space: 坐标范围 x[{mn[0]:.2f},{mx[0]:.2f}] "
            f"y[{mn[1]:.2f},{mx[1]:.2f}]", flush=True,
        )

    out_modes = function_kwargs["function_knots"] if args.space == "kinematic_function" else cfg.L
    margins = cfg.ctr_init_margins if args.space == "implicit_function" else _std_init_margins(cfg, data, out_modes)
    anchors = None
    if args.anchors is not None and args.prior_mode != "noise":
        anchor_ckpt = torch.load(args.anchors, map_location="cpu")
        anchors = anchor_ckpt["anchors"] if isinstance(anchor_ckpt, dict) else anchor_ckpt
        print(f"loaded anchors: {args.anchors}  shape={tuple(anchors.shape)}", flush=True)
    model = LRSFM(
        ctr_init_margins=margins,
        L=out_modes, K=args.K, A=cfg.A,
        high_mean=(
            None if args.space in ("coord", "spline", *FUNCTION_SPACES)
            else stats["train_dct_mean"][out_modes:]
        ),
        space=args.space,
        pred_len=int(data["train_dct_norm"].shape[-2]),
        intent_modes=(
            (cfg.intent_modes if args.intent_modes is None else args.intent_modes)
            if args.space == "sfm_function" else 0
        ),
        intent_loss_weight=(
            cfg.intent_loss_weight
            if args.intent_loss_weight is None else args.intent_loss_weight
        ),
        **function_kwargs,
        obs_len=cfg.obs_len, obs_input_dim=cfg.obs_input_dim,
        d_model=cfg.d_model,
        enc_nhead=cfg.enc_nhead, enc_layers=cfg.enc_layers,
        social_nhead=cfg.social_nhead, social_layers=cfg.social_layers,
        decoder_blocks=cfg.decoder_blocks, decoder_nhead=cfg.decoder_nhead,
        encoder_type=cfg.encoder_type,
        cls_weight=(
            cfg.cls_weight if args.cls_weight is None else args.cls_weight
        ),
        loss_space=(
            cfg.loss_space
            if args.loss_space is None else args.loss_space
        ),
        loss_endpoint_weight=(
            cfg.loss_endpoint_weight
            if args.loss_endpoint_weight is None
            else args.loss_endpoint_weight
        ),
        loss_frame_weight_power=cfg.loss_frame_weight_power,
        prior_weight=args.prior_weight,
        prior_noise=args.prior_noise,
        scorer_weight=args.scorer_weight,
        prior_bias_weight=args.prior_bias_weight,
        repulsion_weight=args.repulsion_weight,
        anchors=anchors,
        prior_length_gains=tuple(
            float(x) for x in args.prior_length_gains.split(",") if x.strip()
        ),
        tail_weight=args.tail_weight,
        learnable_anchor_scale=args.learnable_anchor_scale,
        learnable_anchors=args.learnable_anchors,
        high_head=args.high_head,
        high_weight=args.high_weight,
        high_curv_weight=args.high_curv_weight,
        high_hidden=args.high_hidden,
        learned_basis=(
            0 if args.space in ("coord", "spline", *FUNCTION_SPACES)
            else int(args.learned_basis or cfg.learned_basis)
        ),
        prior_mode=args.prior_mode,
        multi_prior=bool(args.multi_prior),
        function_mixture=bool(
            cfg.function_mixture
            if args.function_mixture is None
            else args.function_mixture
        ),
        function_model=function_model,
        polynomial_order=(
            cfg.polynomial_order
            if args.polynomial_order is None
            else args.polynomial_order
        ),
        pinn_hidden=(
            cfg.pinn_hidden
            if args.pinn_hidden is None
            else args.pinn_hidden
        ),
        pinn_layers=(
            cfg.pinn_layers
            if args.pinn_layers is None
            else args.pinn_layers
        ),
        gait_dt=(
            cfg.gait_dt
            if args.gait_dt is None
            else args.gait_dt
        ),
        kinematic_weight=(
            cfg.kinematic_weight
            if args.kinematic_weight is None
            else args.kinematic_weight
        ),
        curvature_gain=args.curvature_gain,
        curvature_min=args.curvature_min,
        curvature_max=args.curvature_max,
        denoiser_max_delta=args.denoiser_max_delta,
        reconstruction_weight=args.reconstruction_weight,
        denoise_null_weight=args.denoise_null_weight,
        clean_smooth_weight=args.clean_smooth_weight,
        function_smooth_weight=(
            cfg.function_smooth_weight
            if args.function_smooth_weight is None
            else args.function_smooth_weight
        ),
        use_scene=cfg.use_scene,
        scene_grid=cfg.scene_grid,
        social_fusion=cfg.social_fusion,
        prior_neighbors=cfg.prior_neighbors,
        anchor_speed_scale=cfg.anchor_speed_scale,
        anchor_func=cfg.anchor_func,
        aux_head=cfg.aux_head,
        aux_weight=cfg.aux_weight,
        aux_hidden=cfg.aux_hidden,
        compat_decoder=(cfg.encoder_type == "trajectory"),
    ).to(device)
    if args.init_ckpt is not None:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
        state = ckpt.get("ema", ckpt)
        model.load_state_dict(state, strict=True)
    if args.denoiser_ckpt is not None and args.prior_mode != "noise":
        denoiser_ckpt = torch.load(
            args.denoiser_ckpt, map_location=device, weights_only=True
        )
        model.prior.denoiser.load_state_dict(
            denoiser_ckpt["denoiser"], strict=True
        )
        if args.freeze_denoiser:
            model.prior.denoiser_frozen = True
            for parameter in model.prior.denoiser.parameters():
                parameter.requires_grad_(False)
            print(
                f"frozen denoiser loaded: {args.denoiser_ckpt}",
                flush=True,
            )
        else:
            print(
                f"warm-start denoiser (trainable): {args.denoiser_ckpt}",
                flush=True,
            )
    if args.prior_mode != "noise" and args.prior_length_calib and args.multi_prior:
        # 用训练集上 GT 终点距离 / 先验终点距离的中位数做全局长度校准
        model.eval()
        with torch.no_grad():
            n_cal = min(4096, len(data["train_obs"]))
            hist = data["train_obs"][:n_cal][..., 2:4]
            priors, _ = model.prior(hist)
            prior_len = priors[..., -1, :].norm(dim=-1)          # [n, F]
            gt_len = data["train_pred_rel"][:n_cal][..., -1, :].norm(dim=-1)
            ratio = (
                gt_len[:, None] / prior_len.clamp_min(0.05)
            ).median()
        model.prior.length_scale.fill_(float(ratio))
        print(f"prior length calibration: scale={float(ratio):.4f}", flush=True)
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

    forward_kwargs = {
        "contrastive_weight": cfg.contrastive_weight,
        "loss_reg_reduction": cfg.loss_reg_reduction,
        "sdl_skip_best_m":    cfg.sdl_skip_best_m,
        "sdl_skip_worst_m":   cfg.sdl_skip_worst_m,
        "sdl_std_pull_weight":      cfg.sdl_std_pull_weight,
        "sdl_std_pull_scale":       cfg.sdl_std_pull_scale,
    }
    eval_fn = lambda m: evaluate(
        m, data, stats, K=args.K, steps=args.steps,
        solver=args.solver,
        lin_poly_p=args.lin_poly_p,
        lin_poly_long_step=args.lin_poly_long_step,
        tied_noise=args.tied_noise,
    )

    best = train(
        model, data, stats,
        epochs=args.epochs or cfg.epochs, bs=cfg.bs, lr=cfg.lr,
        weight_decay=cfg.weight_decay, optimizer=cfg.optimizer,
        ema_decay=cfg.ema_decay,
        forward_kwargs=forward_kwargs,
        eval_fn=eval_fn, eval_every=args.eval_every,
        selection_metric=args.selection_metric,
        warmup_frac=cfg.warmup_frac,
        sdl_stop_epoch=cfg.sdl_stop_epoch,
        save_path=_save_path(cfg, args.ckpt_dir), name=name,
    )

    res = evaluate(
        best, data, stats, K=args.K, steps=args.steps,
        solver=args.solver,
        lin_poly_p=args.lin_poly_p,
        lin_poly_long_step=args.lin_poly_long_step,
        tied_noise=args.tied_noise,
    )
    print(f"  >> {name}: minADE={res['minADE']:.4f}  minFDE={res['minFDE']:.4f}")


if __name__ == "__main__":
    main()
