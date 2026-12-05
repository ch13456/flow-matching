"""Visualize best-of-K predictions on the ETH test set.

All trajectories are drawn in the heading-rotated frame anchored at the last
observed point (obs channels 2:4 and test_pred_rel already live in it).
"""
import argparse
import os
import sys
from dataclasses import replace

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from lr_sfm import LRSFM, prepare_ethucy
from lr_sfm.configs import load_config
from lr_sfm.dct import device, set_seed, complete_dct_high_modes, idct_1d, set_time_basis
from lr_sfm.trainer import _dct_padding, _scene_batch
from lr_sfm.implicit import FUNCTION_SPACES, checkpoint_function_space, implicit_geometry_from_state
from lr_sfm.sfm import sfm_geometry_from_state
from lr_sfm.dpsf import dpsf_geometry_from_state
from lr_sfm.environment import wall_options_from_state
from lr_sfm.vlm import vlm_batch, vlm_options_from_state, check_vlm_cache
from lr_sfm.kinematic import function_config_from_state


def build_model(cfg, state, prior_mode, anchors=None, prior_length_gains=(1.0,),
                learnable_anchor_scale=0, learnable_anchors=0,
                high_head=0, high_weight=0.3, high_curv_weight=0.0,
                high_hidden=64, aux_head=0, aux_hidden=128, space="dct"):
    saved_function = function_config_from_state(state)
    saved_space = checkpoint_function_space(state)
    if space == "auto":
        space = saved_space or "dct"
    if (space in FUNCTION_SPACES or saved_space) and space != saved_space:
        raise ValueError("Visualization space does not match the function checkpoint")
    function_kwargs = {
        key: value for key, value in saved_function.items()
        if key.startswith("function_")
    }
    pred_len = saved_function.get("pred_len", 12)
    if space == "implicit_function":
        pred_len, hidden, dt = implicit_geometry_from_state(state)
        function_kwargs = {"function_hidden": hidden, "function_dt": dt}
    elif space == "sfm_function":
        pred_len, knots, dt, tau = sfm_geometry_from_state(state)
        intent_weight = state.get("intent_mode_emb.weight")
        function_kwargs = {
            "sfm_knots": knots, "function_dt": dt, "sfm_tau": tau,
            "intent_modes": int(intent_weight.shape[0]) if intent_weight is not None else 0,
        }
        function_kwargs.update(vlm_options_from_state(state))
    elif space == "dpsf_function":
        pred_len, dt, max_neighbors = dpsf_geometry_from_state(state)
        function_kwargs = {"function_dt": dt, "dpsf_max_neighbors": max_neighbors}
        function_kwargs.update(wall_options_from_state(state))
        function_kwargs.update(vlm_options_from_state(state))
    model_k = int(state["motion_query_emb.weight"].shape[0])
    # 从 checkpoint 自动推断是否使用可学习正交基
    learned_basis = 1 if ("basis_param" in state and space == "dct") else 0
    # 从 checkpoint 自动推断是否带辅助头及其宽度
    if "aux_head.0.weight" in state:
        aux_head = 1
        aux_hidden = int(state["aux_head.0.weight"].shape[0])
    model = LRSFM(
        ctr_init_margins=cfg.ctr_init_margins,
        L=saved_function.get("function_knots", cfg.L), K=model_k, A=cfg.A,
        obs_len=saved_function.get("obs_len", cfg.obs_len),
        pred_len=pred_len,
        obs_input_dim=cfg.obs_input_dim,
        **function_kwargs,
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
        prior_mode=prior_mode,
        multi_prior=True,
        function_mixture=("prior.mode_embedding" in state),
        anchors=anchors,
        prior_length_gains=prior_length_gains,
        learnable_anchor_scale=learnable_anchor_scale,
        learnable_anchors=learnable_anchors,
        high_head=high_head,
        high_weight=high_weight,
        high_curv_weight=high_curv_weight,
        high_hidden=high_hidden,
        aux_head=aux_head,
        aux_hidden=aux_hidden,
        learned_basis=learned_basis,
        space=space,
    ).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if [k for k in missing if k != "prior.length_scale"] or unexpected:
        raise RuntimeError(
            f"checkpoint mismatch: missing={missing} unexpected={unexpected}"
        )
    model.eval()
    return model


@torch.no_grad()
def predict(model, data, stats, idx, K, steps=3, solver="euler", lin_poly_p=5,
            families=False, untied=True):
    obs = data["test_obs"][idx]
    nbr = data["test_nbr_obs"][idx] if data.get("test_nbr_obs") is not None else None
    nbrm = data["test_nbr_mask"][idx] if data.get("test_nbr_mask") is not None else None
    scene = _scene_batch(data.get("test_scene_map"), idx, obs.device)
    walls = data["test_wall_segments"][idx] if data.get("test_wall_segments") is not None else None
    wall_mask = data["test_wall_mask"][idx] if data.get("test_wall_mask") is not None else None
    fut = data["test_pred_rel"][idx]

    samp, _ = model.sample(
        obs, K=K, steps=steps,
        neighbor_obs=nbr, neighbor_mask=nbrm,
        scene_heatmap=scene,
        wall_segments=walls, wall_mask=wall_mask,
        vlm_environment=vlm_batch(data, "test", idx, obs.device),
        solver=solver,
        lin_poly_p=lin_poly_p,
        tied_noise=not untied,
        dct_min=stats["minmax_min"],
        dct_max=stats["minmax_max"],
    )

    mn, mx = stats["minmax_min"], stats["minmax_max"]
    L = model.L
    if model.space == "dct":
        mean_high, lin_w, full_frames = _dct_padding(stats, L, obs.device)
    else:
        mean_high = lin_w = full_frames = None
    B = obs.shape[0]
    if model.space in FUNCTION_SPACES:
        pred_rel = model.decode_function(
            obs, samp, neighbor_obs=nbr, neighbor_mask=nbrm, wall_segments=walls, wall_mask=wall_mask,
        )
    else:
        coarse = samp.reshape(B * K, L, 2)
        coarse = (coarse + 1.0) / 2.0 * (mx[:L] - mn[:L]) + mn[:L]
        full = model.compose_full_dct(
            coarse, mean_high=mean_high, linear_weight=lin_w,
            full_frames=full_frames,
        )
        T = model.pred_len if model.space == "spline" else full.shape[1]
        pred_rel = model.basis_decode(full).reshape(B, K, T, 2)
    err = (pred_rel - fut.unsqueeze(1)).norm(dim=-1)

    fam = None
    if families and model.prior_mode != "noise":
        base, _ = model.prior(
            obs[..., 2:4], neighbor_obs=nbr, neighbor_mask=nbrm,
        )
        if base.dim() == 4:
            fam = base
            f_base = len(getattr(model.prior, "families", []))
            if f_base and fam.shape[1] > f_base:
                # 只画长度增益最接近 1.0 的那一层，避免 60 条曲线太乱
                g = fam.shape[1] // f_base
                gains = torch.tensor(model.prior.length_gains)
                gi = int((gains - 1.0).abs().argmin())
                fam = fam.reshape(fam.shape[0], g, f_base, *fam.shape[2:])[:, gi]
    return obs, pred_rel, fut, err, fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    local_config = os.path.join(REPO, "config", "ethucy_eth.yaml")
    default_config = local_config if os.path.exists(local_config) else os.path.join(
        os.path.dirname(REPO), "config", "ethucy_eth.yaml",
    )
    ap.add_argument("--config", default=default_config)
    local_data = os.path.join(REPO, "data", "trajectory_standard")
    default_data = local_data if os.path.exists(local_data) else os.path.join(
        os.path.dirname(REPO), "data", "trajectory_standard",
    )
    ap.add_argument("--data-root", default=default_data)
    ap.add_argument("--wall-geometry", default=None,
                    help="world-coordinate wall JSON used for the wall-conditioned checkpoint")
    ap.add_argument("--vlm-features", default=None,
                    help="spatial scene feature cache for the VLM-conditioned checkpoint")
    ap.add_argument("--prior-mode", choices=["function", "zero", "noise"],
                    default="noise")
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--solver", choices=["euler", "lin_poly"], default="euler")
    ap.add_argument(
        "--space", choices=["auto", "dct", "coord", "spline", *FUNCTION_SPACES],
        default="auto",
    )
    ap.add_argument("--lin-poly-p", type=int, default=5)
    ap.add_argument("--families", action="store_true",
                    help="overlay the 4 function-prior family curves")
    ap.add_argument("--anchors", default=None,
                    help="path to the anchor bank used when the ckpt was trained")
    ap.add_argument("--basis", default=None,
                    help="path to a PCA time basis (must match training)")
    ap.add_argument("--prior-length-gains", default="1.0",
                    help="comma-separated length scales used in training")
    ap.add_argument("--learnable-anchor-scale", type=int, default=0)
    ap.add_argument("--learnable-anchors", type=int, default=0)
    ap.add_argument("--high-head", type=int, default=0)
    ap.add_argument("--high-weight", type=float, default=0.3)
    ap.add_argument("--high-curv-weight", type=float, default=0.0)
    ap.add_argument("--high-hidden", type=int, default=64)
    ap.add_argument("--samples", type=int, default=9)
    ap.add_argument("--indices", default=None,
                    help="逗号分隔的测试样本下标，指定时忽略 --samples 的随机采样")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = replace(
        load_config(args.config),
        padding="linear",
    )
    if getattr(args, "basis", None):
        ckpt = torch.load(args.basis, map_location="cpu")
        basis = ckpt["basis"] if isinstance(ckpt, dict) else ckpt
        set_time_basis(basis)
        print(f"loaded time basis: {args.basis}  shape={tuple(basis.shape)}", flush=True)
    data, stats = prepare_ethucy(
        test_scene=cfg.scene,
        data_root=args.data_root,
        wall_geometry=args.wall_geometry,
        vlm_features=args.vlm_features,
        padding=cfg.padding,
        obs_input_dim=cfg.obs_input_dim,
        load_scene_heatmap=cfg.use_scene and args.space not in ("auto", *FUNCTION_SPACES),
        scene_grid=cfg.scene_grid,
    )
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    state = state.get("ema", state)
    check_vlm_cache(data, vlm_options_from_state(state))
    if wall_options_from_state(state)["wall_environment"] != (args.wall_geometry is not None):
        ap.error("Wall-conditioned checkpoints require --wall-geometry; other checkpoints omit it")
    if args.space == "auto":
        args.space = checkpoint_function_space(state) or "dct"
    anchors = None
    if args.anchors is not None and args.prior_mode != "noise":
        anchor_ckpt = torch.load(args.anchors, map_location="cpu")
        anchors = anchor_ckpt["anchors"] if isinstance(anchor_ckpt, dict) else anchor_ckpt
    model = build_model(
        cfg, state, args.prior_mode, anchors=anchors,
        prior_length_gains=tuple(
            float(x) for x in args.prior_length_gains.split(",") if x.strip()
        ),
        learnable_anchor_scale=args.learnable_anchor_scale,
        learnable_anchors=args.learnable_anchors,
        high_head=args.high_head,
        high_weight=args.high_weight,
        high_curv_weight=args.high_curv_weight,
        high_hidden=args.high_hidden,
        space=args.space,
    )

    if getattr(model, "learned_basis", False) or model.space == "spline":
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

    n = len(data["test_obs"])
    if args.indices:
        pick = np.array([int(x) for x in args.indices.split(",") if x.strip()])
    else:
        rng = np.random.default_rng(args.seed)
        pick = np.sort(rng.choice(n, size=min(args.samples, n), replace=False))
    obs, pred, fut, err, fam = predict(
        model, data, stats, pick, args.K,
        steps=args.steps, solver=args.solver, lin_poly_p=args.lin_poly_p,
        families=args.families,
    )

    cols = 3
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows))
    axes = np.atleast_1d(axes).ravel()
    for a in axes[len(pick):]:
        a.axis("off")

    for j in range(len(pick)):
        ax = axes[j]
        h = obs[j, :, 2:4].cpu().numpy()
        g = fut[j].cpu().numpy()
        p = pred[j].cpu().numpy()
        ade_k = err[j].mean(dim=-1)
        best = int(ade_k.argmin())
        best_ade = float(ade_k[best])
        best_fde = float(err[j, best, -1])

        for k in range(p.shape[0]):
            ax.plot(p[k, :, 0], p[k, :, 1], color="tab:blue",
                    lw=0.8, alpha=0.25)
        if fam is not None:
            f = fam[j].cpu().numpy()
            cmap = plt.get_cmap("turbo")
            for fi in range(f.shape[0]):
                color = cmap(fi / max(1, f.shape[0] - 1))
                ax.plot(f[fi, :, 0], f[fi, :, 1], color=color, lw=1.2,
                        alpha=0.85,
                        label=f"priors ({f.shape[0]})" if fi == 0 else None)
        ax.plot(p[best, :, 0], p[best, :, 1], color="tab:red", lw=2.0,
                label="best pred")
        ax.plot(g[:, 0], g[:, 1], color="black", lw=1.8, ls="--",
                label="GT")
        ax.plot(h[:, 0], h[:, 1], color="tab:gray", lw=1.2, marker="o",
                ms=2.5, label="obs")
        ax.scatter([0], [0], color="tab:green", s=40, zorder=5,
                   label="last obs")

        ax.set_title(f"minADE {best_ade:.3f} / minFDE {best_fde:.3f}",
                     fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(args.title or f"ETH test predictions (K={args.K})",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
