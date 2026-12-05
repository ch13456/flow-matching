"""Stage 1: train the history denoiser with a 20-frame function-fit target.

The clean history is not available, so we build a teacher target from the
observed eight frames plus the future twelve frames: fit one smooth function
to all twenty points, then evaluate it on the first eight time steps.

    python scripts/train_denoiser.py --config config/ethucy_eth.yaml
"""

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


def build_basis(
    frames: int = 20,
    modes: int = 4,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    t = torch.arange(1, frames + 1, device=device, dtype=dtype)
    ramp = t / max(frames - 1, 1)
    sines = [
        torch.sin(
            math.pi * t * (mode + 1) / max(frames - 1, 1)
        )
        for mode in range(modes)
    ]
    return torch.stack([ramp] + sines, dim=1)


def build_clean_target(
    history: torch.Tensor,
    future: torch.Tensor,
    basis: torch.Tensor,
    ridge: float,
) -> torch.Tensor:
    """Fit all 20 points and return the fitted values on the first 8."""
    points = torch.cat([history, future], dim=1)
    count = basis.shape[1]
    lhs = basis.T @ basis + ridge * torch.eye(
        count, device=basis.device, dtype=basis.dtype
    )
    inverse = torch.linalg.inv(lhs)
    rhs = torch.einsum("tk,ntd->nkd", basis, points)
    coefficients = torch.einsum("ij,njd->nid", inverse, rhs)
    return torch.einsum(
        "tk,nkd->ntd", basis[: history.shape[1]], coefficients
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default="data/trajectory_standard")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--modes", type=int, default=4)
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="ckpt/denoiser_eth.pt")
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

    train_history = data["train_obs"][:, :, 2:4].float()
    train_future = data["train_pred_rel"].float()
    test_history = data["test_obs"][:, :, 2:4].float()
    test_future = data["test_pred_rel"].float()

    basis = build_basis(
        frames=train_history.shape[1] + train_future.shape[1],
        modes=args.modes,
        device=train_history.device,
        dtype=train_history.dtype,
    )
    with torch.no_grad():
        train_target = build_clean_target(
            train_history, train_future, basis, args.ridge
        )
        test_target = build_clean_target(
            test_history, test_future, basis, args.ridge
        )

    model = HistoryDenoiser(
        past_frames=train_history.shape[1]
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05
    )

    count = len(train_history)
    print(f"train windows {count}", flush=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    best_l1 = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(count, device=device)
        total = 0.0
        batches = 0
        for start in range(0, count, args.batch_size):
            index = order[start:start + args.batch_size]
            prediction = model(train_history[index])
            loss = F.l1_loss(prediction, train_target[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
            batches += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            test_prediction = F.l1_loss(
                model(test_history), test_target
            ).item()
        print(
            f"epoch={epoch} train_l1={total / max(batches,1):.5f} "
            f"test_l1={test_prediction:.5f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )
        if test_prediction < best_l1:
            best_l1 = test_prediction
            best_epoch = epoch
            torch.save(
                {
                    "denoiser": model.state_dict(),
                    "modes": args.modes,
                    "ridge": args.ridge,
                    "epoch": epoch,
                    "test_l1": best_l1,
                },
                args.output,
            )
            print(
                f"saved best epoch={epoch} test_l1={best_l1:.5f}",
                flush=True,
            )
    print(f"best epoch={best_epoch} test_l1={best_l1:.5f}", flush=True)


if __name__ == "__main__":
    main()
