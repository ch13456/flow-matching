"""Evaluate a stage-1 denoiser checkpoint."""

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lr_sfm import prepare_ethucy
from lr_sfm.configs import load_config
from lr_sfm.dct import device, set_seed
from lr_sfm.prior import HistoryDenoiser

from scripts.train_denoiser import build_basis, build_clean_target


def fitted_slope(history: torch.Tensor) -> torch.Tensor:
    """Weighted least-squares slope over the eight history points."""
    frames = history.shape[1]
    time = torch.arange(
        1 - frames, 1, device=history.device, dtype=history.dtype
    )
    weights = torch.exp(time / 3.0)
    time_mean = (weights * time).sum() / weights.sum()
    position_mean = (
        weights[None, :, None] * history
    ).sum(dim=1) / weights.sum()
    slope = (
        weights[None, :, None]
        * (time - time_mean)[None, :, None]
        * (history - position_mean[:, None, :])
    ).sum(dim=1) / (
        weights * (time - time_mean).square()
    ).sum()
    return slope


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default="data/trajectory_standard")
    parser.add_argument("--ckpt", default="ckpt/denoiser_eth.pt")
    parser.add_argument("--modes", type=int, default=4)
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = load_config(args.config)
    data, _ = prepare_ethucy(
        test_scene=cfg.scene,
        data_root=args.data_root,
        padding=cfg.padding,
        obs_input_dim=cfg.obs_input_dim,
        load_scene_heatmap=False,
    )
    history = data["test_obs"][:, :, 2:4].float()
    future = data["test_pred_rel"].float()
    basis = build_basis(
        frames=history.shape[1] + future.shape[1],
        modes=args.modes,
        device=history.device,
        dtype=history.dtype,
    )
    target = build_clean_target(history, future, basis, args.ridge)

    model = HistoryDenoiser(
        past_frames=history.shape[1]
    ).to(device)
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["denoiser"], strict=True)
    model.eval()

    with torch.no_grad():
        clean = model(history)
        raw_error = F.l1_loss(history, target).item()
        clean_error = F.l1_loss(clean, target).item()
        delta = clean - history
        raw_smooth = (
            history[:, 2:] - 2 * history[:, 1:-1] + history[:, :-2]
        ).pow(2).mean().item()
        clean_smooth = (
            clean[:, 2:] - 2 * clean[:, 1:-1] + clean[:, :-2]
        ).pow(2).mean().item()

    print(f"samples                {len(history)}")
    print(f"raw L1 to teacher      {raw_error:.5f}")
    print(f"denoised L1 to teacher {clean_error:.5f}")
    print(f"improvement            {100*(1-clean_error/raw_error):.1f}%")
    print(f"|delta| mean            {delta.norm(dim=-1).mean().item():.5f} m")
    print(f"|delta| max             {delta.norm(dim=-1).max().item():.5f} m")
    print(f"raw smoothness         {raw_smooth:.6f}")
    print(f"clean smoothness       {clean_smooth:.6f}")

    future_time = torch.arange(
        1, future.shape[1] + 1, device=device, dtype=history.dtype
    )
    raw_slope = fitted_slope(history)
    clean_slope = fitted_slope(clean)
    raw_prior = raw_slope[:, None, :] * future_time[None, :, None]
    clean_prior = clean_slope[:, None, :] * future_time[None, :, None]
    raw_ade = (raw_prior - future).norm(dim=-1).mean().item()
    clean_ade = (clean_prior - future).norm(dim=-1).mean().item()
    print(f"raw function ADE       {raw_ade:.5f}")
    print(f"denoised function ADE  {clean_ade:.5f}")
    print(f"function improvement   {100*(1-clean_ade/raw_ade):.1f}%")


if __name__ == "__main__":
    main()
