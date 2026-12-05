"""Check trajectory reconstruction error without training a model."""

from __future__ import annotations

import argparse
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from lr_sfm import prepare_ethucy
from lr_sfm.basis import bspline_decode, bspline_encode
from lr_sfm.dct import dct_1d, idct_1d


def _rmse(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float((prediction - target).pow(2).mean().sqrt())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="zara1")
    parser.add_argument("--data-root", default="data/trajectory_standard")
    parser.add_argument("--spline-controls", default="4,5,6,7")
    parser.add_argument("--dct-modes", type=int, default=4)
    args = parser.parse_args()

    data, _ = prepare_ethucy(
        test_scene=args.scene,
        data_root=args.data_root,
        padding="linear",
    )
    with torch.no_grad():
        for split in ("train_pred_rel", "test_pred_rel"):
            trajectory = data[split].float()
            print(f"{args.scene}/{split}: N={len(trajectory)}")
            for count in args.spline_controls.split(","):
                controls = int(count)
                coeff = bspline_encode(
                    trajectory, controls, fixed_origin=True,
                )
                recon = bspline_decode(coeff, trajectory.shape[-2])
                print(
                    f"  spline C={controls:2d} fixed-origin "
                    f"RMSE={_rmse(recon, trajectory):.6f}"
                )

            full_dct = dct_1d(trajectory)
            low = full_dct[..., : args.dct_modes, :]
            truncated = torch.zeros_like(full_dct)
            truncated[..., : args.dct_modes, :] = low
            recon = idct_1d(truncated)
            print(
                f"  DCT L={args.dct_modes} truncation "
                f"RMSE={_rmse(recon, trajectory):.6f}"
            )


if __name__ == "__main__":
    main()
