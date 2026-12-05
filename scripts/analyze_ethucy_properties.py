"""Compute trajectory and neighbourhood statistics for ETH-UCY subsets.

This script intentionally uses only NumPy and the standard library so it can
run without the model dependencies. It mirrors the window sampling in
``lr_sfm.data._standard_subset_samples`` and writes one JSON report.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import plistlib
from collections.abc import Iterable

import numpy as np


INIT_POSITION = 10000.0


def _load_subset(root: str, name: str):
    plist_path = os.path.join(root, "datasets", "subsets", f"{name}.plist")
    with open(plist_path, "rb") as handle:
        info = plistlib.load(handle)
    csv_path = os.path.join(root, info["dataset_dir"], "true_pos_.csv")
    rows = np.genfromtxt(csv_path, delimiter=",").T.astype(np.float32)
    order = [int(i) for i in info["order"]]
    sample_rate, frame_rate = [float(i) for i in info["paras"]]
    frame_step = max(1, int(0.4 / (sample_rate / frame_rate)))
    dt = frame_step * sample_rate / frame_rate

    frames = sorted(set(rows[:, 0].astype(np.int32).tolist()))
    ped_ids = sorted(set(rows[:, 1].astype(np.int32).tolist()))
    frame_to_i = {frame: i for i, frame in enumerate(frames)}
    ped_to_i = {ped: i for i, ped in enumerate(ped_ids)}
    matrix = INIT_POSITION * np.ones(
        (len(frames), len(ped_ids), 2), dtype=np.float32
    )
    for row in rows:
        matrix[
            frame_to_i[int(row[0])], ped_to_i[int(row[1])]
        ] = [row[2 + order[0]], row[2 + order[1]]]
    return matrix, frames, dt, frame_step


def _iter_windows(matrix: np.ndarray, obs_len: int, pred_len: int,
                  frame_step: int):
    seq_len = obs_len + pred_len
    for ped_i in range(matrix.shape[1]):
        base = matrix[:, ped_i, 0]
        diff = base[:-1] - base[1:]
        appear = np.where(diff > INIT_POSITION / 2)[0]
        disappear = np.where(diff < -INIT_POSITION / 2)[0]
        start = int(appear[0] + 1) if len(appear) else 0
        end = int(disappear[0] + 1) if len(disappear) else len(base)
        for frame in range(start, end, frame_step):
            stop = frame + seq_len * frame_step
            if stop > end:
                break
            indices = np.arange(frame, stop, frame_step)
            traj = matrix[indices, ped_i]
            if np.any(traj[:, 0] >= INIT_POSITION / 2):
                continue
            yield frame, ped_i, indices, traj


def _safe_quantile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.quantile(values, q))


def _heading_angle(vectors: np.ndarray) -> np.ndarray:
    return np.arctan2(vectors[:, 1], vectors[:, 0])


def _angle_difference(current: np.ndarray, previous: np.ndarray) -> np.ndarray:
    delta = current - previous
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def _dct(traj: np.ndarray) -> np.ndarray:
    length = traj.shape[0]
    index = np.arange(length, dtype=np.float32)
    basis = np.cos(
        np.pi
        * (index[:, None] + 0.5)
        * index[None, :]
        / length
    ).astype(np.float32)
    return np.einsum("td,tm->md", traj, basis)


def _idct(coeff: np.ndarray) -> np.ndarray:
    length = coeff.shape[0]
    index = np.arange(length, dtype=np.float32)
    basis = np.cos(
        np.pi
        * (index[:, None] + 0.5)
        * index[None, :]
        / length
    ).astype(np.float32)
    basis[:, 0] *= 0.5
    return np.einsum("md,tm->td", coeff, basis) * (2.0 / length)


def _truncated_dct_error(traj: np.ndarray, keep: int) -> tuple[float, float]:
    coeff = _dct(traj)
    coeff[keep:] = 0.0
    recon = _idct(coeff)
    rmse = float(np.sqrt(np.mean(np.sum((recon - traj) ** 2, axis=1))))
    endpoint = float(np.linalg.norm(recon[-1] - traj[-1]))
    return rmse, endpoint


def _summarise_subset(
    root: str,
    name: str,
    *,
    obs_len: int = 8,
    pred_len: int = 12,
    neighbour_radius: float = 2.0,
) -> dict:
    matrix, frames, dt, frame_step = _load_subset(root, name)

    records = []
    n_windows = 0
    for source_frame, ped_i, indices, traj in _iter_windows(
        matrix, obs_len, pred_len, frame_step
    ):
        n_windows += 1
        dt_local = dt
        future = traj[obs_len:] - traj[obs_len - 1]
        full_steps = np.diff(
            np.vstack([traj[obs_len - 1], future]), axis=0
        )
        hist_steps = np.diff(traj[:obs_len], axis=0)
        hist_speed = np.linalg.norm(hist_steps, axis=1) / dt_local
        future_step_dist = np.linalg.norm(full_steps, axis=1)
        path_length = float(future_step_dist.sum())
        end_distance = float(np.linalg.norm(future[-1]))
        speed = future_step_dist / dt_local
        median_speed = float(np.median(speed))
        speed_cv = float(
            np.std(speed) / max(float(np.mean(speed)), 1e-6)
        )
        stop_go = float(
            np.max(speed) / max(float(np.median(speed)), 0.05)
        )
        straightness = float(
            end_distance / max(path_length, 1e-6)
        )

        # Deviation from the straight chord joining the last observation and
        # the true endpoint measures how much shape a function prior must add.
        times = np.arange(1, pred_len + 1, dtype=np.float32) / pred_len
        chord = times[:, None] * future[-1][None, :]
        curve_ratio = float(
            np.sqrt(np.mean(np.sum((future - chord) ** 2, axis=1)))
            / max(end_distance, 1e-6)
        )
        dct4_rmse, dct4_endpoint = _truncated_dct_error(future, 4)
        dct6_rmse, _ = _truncated_dct_error(future, 6)

        valid_steps = future_step_dist > 0.05
        if int(valid_steps.sum()) >= 2:
            headings = _heading_angle(full_steps[valid_steps])
            turns = _angle_difference(headings[1:], headings[:-1])
            mean_abs_turn = float(np.mean(np.abs(turns)))
            max_abs_turn = float(np.max(np.abs(turns)))
            turn_total = float(np.sum(np.abs(turns)))
        else:
            mean_abs_turn = 0.0
            max_abs_turn = 0.0
            turn_total = 0.0
        curvature = turn_total / max(path_length, 0.05)

        if np.linalg.norm(hist_steps[-1]) > 0.05 and end_distance > 0.05:
            heading = _heading_angle(hist_steps[-1][None, :])[0]
            endpoint_heading = _heading_angle(future[-1][None, :])[0]
            heading_change = float(abs(
                ((endpoint_heading - heading + np.pi) % (2 * np.pi)) - np.pi
            ))
        else:
            heading_change = 0.0

        # Neighbours visible at the last observed frame.
        frame_i = indices[obs_len - 1]
        positions = matrix[frame_i]
        valid_neighbours = positions[:, 0] < INIT_POSITION / 2
        valid_neighbours[ped_i] = False
        distances = np.linalg.norm(
            positions[valid_neighbours] - traj[obs_len - 1], axis=1
        )
        neighbour_count = int(distances.size)
        nearest_neighbour = float(
            distances.min() if neighbour_count else 50.0
        )
        within_radius = int((distances <= neighbour_radius).sum())

        records.append((
            median_speed,
            end_distance,
            path_length,
            straightness,
            curve_ratio,
            mean_abs_turn,
            max_abs_turn,
            curvature,
            speed_cv,
            stop_go,
            heading_change,
            neighbour_count,
            nearest_neighbour,
            within_radius,
            float(np.median(hist_speed)),
            dct4_rmse,
            dct4_endpoint,
            dct6_rmse,
        ))

    values = np.asarray(records, dtype=np.float64)
    if not len(values):
        raise ValueError(f"No valid windows for {name}")

    columns = {
        "median_speed": values[:, 0],
        "end_distance": values[:, 1],
        "path_length": values[:, 2],
        "straightness": values[:, 3],
        "curve_ratio": values[:, 4],
        "mean_abs_turn": values[:, 5],
        "max_abs_turn": values[:, 6],
        "curvature": values[:, 7],
        "speed_cv": values[:, 8],
        "stop_go": values[:, 9],
        "heading_change": values[:, 10],
        "neighbour_count": values[:, 11],
        "nearest_neighbour": values[:, 12],
        "within_radius": values[:, 13],
        "history_median_speed": values[:, 14],
        "dct4_rmse": values[:, 15],
        "dct4_endpoint": values[:, 16],
        "dct6_rmse": values[:, 17],
    }
    moving = columns["median_speed"] >= 0.5
    curved = columns["end_distance"] >= 0.5

    def _feature_block(mask: np.ndarray, keys: list[str]) -> dict:
        block = {
            key: {
                "p10": _safe_quantile(columns[key][mask], 0.1),
                "median": _safe_quantile(columns[key][mask], 0.5),
                "p90": _safe_quantile(columns[key][mask], 0.9),
                "mean": (
                    float(np.mean(columns[key][mask]))
                    if int(mask.sum())
                    else float("nan")
                ),
            }
            for key in keys
        }
        block["n"] = int(mask.sum())
        return block

    report = {
        "name": name,
        "dt": dt,
        "frame_step": frame_step,
        "prediction_horizon_seconds": pred_len * dt,
        "n_windows": n_windows,
        "motion_mix": {
            "stationary_lt_0_5_mps": float(
                np.mean(columns["median_speed"] < 0.5)
            ),
            "slow_0_5_to_1_0_mps": float(
                np.mean(
                    (columns["median_speed"] >= 0.5)
                    & (columns["median_speed"] < 1.0)
                )
            ),
            "fast_ge_1_0_mps": float(
                np.mean(columns["median_speed"] >= 1.0)
            ),
        },
        "turning_mix": {
            "gentle_lt_15deg": float(
                np.mean(columns["max_abs_turn"] < math.radians(15))
            ),
            "curve_15_to_45deg": float(
                np.mean(
                    (columns["max_abs_turn"] >= math.radians(15))
                    & (columns["max_abs_turn"] < math.radians(45))
                )
            ),
            "turn_45_to_90deg": float(
                np.mean(
                    (columns["max_abs_turn"] >= math.radians(45))
                    & (columns["max_abs_turn"] < math.radians(90))
                )
            ),
            "reverse_ge_90deg": float(
                np.mean(columns["max_abs_turn"] >= math.radians(90))
            ),
        },
        "crowding": {
            "median_neighbours": _safe_quantile(
                columns["neighbour_count"], 0.5
            ),
            "median_nearest_distance": _safe_quantile(
                columns["nearest_neighbour"], 0.5
            ),
            "p90_nearest_distance": _safe_quantile(
                columns["nearest_neighbour"], 0.9
            ),
            f"median_neighbours_within_{neighbour_radius:g}m": _safe_quantile(
                columns["within_radius"], 0.5
            ),
        },
        "speed_predictiveness": {
            "history_to_future_speed_correlation": float(
                np.corrcoef(
                    columns["history_median_speed"],
                    columns["median_speed"],
                )[0, 1]
            ),
            "history_to_endpoint_correlation": float(
                np.corrcoef(
                    columns["history_median_speed"],
                    columns["end_distance"],
                )[0, 1]
            ),
            "stationary_history_future_speed_median": _safe_quantile(
                columns["median_speed"][
                    columns["history_median_speed"] < 0.5
                ],
                0.5,
            ),
            "moving_history_future_speed_median": _safe_quantile(
                columns["median_speed"][
                    columns["history_median_speed"] >= 0.5
                ],
                0.5,
            ),
            "stationary_history_endpoint_median": _safe_quantile(
                columns["end_distance"][
                    columns["history_median_speed"] < 0.5
                ],
                0.5,
            ),
            "moving_history_endpoint_median": _safe_quantile(
                columns["end_distance"][
                    columns["history_median_speed"] >= 0.5
                ],
                0.5,
            ),
        },
        "moving_windows": _feature_block(
            moving,
            [
                "end_distance",
                "path_length",
                "straightness",
                "curve_ratio",
                "mean_abs_turn",
                "max_abs_turn",
                "curvature",
                "speed_cv",
                "stop_go",
                "heading_change",
            ],
        ),
        "nondegenerate_moving_windows": _feature_block(
            moving & curved,
            [
                "end_distance",
                "path_length",
                "straightness",
                "curve_ratio",
                "mean_abs_turn",
                "max_abs_turn",
                "curvature",
            ],
        ),
        "features": {
            key: {
                "p10": _safe_quantile(val, 0.1),
                "median": _safe_quantile(val, 0.5),
                "p90": _safe_quantile(val, 0.9),
                "mean": float(np.mean(val)),
            }
            for key, val in columns.items()
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default="data/trajectory_standard",
        help="Directory containing datasets/ and data/.",
    )
    parser.add_argument(
        "--scenes",
        default="eth,hotel,univ,zara1,zara2",
    )
    parser.add_argument("--obs-len", type=int, default=8)
    parser.add_argument("--pred-len", type=int, default=12)
    parser.add_argument("--neighbour-radius", type=float, default=2.0)
    parser.add_argument("--out", default="dataset_properties.json")
    args = parser.parse_args()

    scenes: Iterable[str] = [
        item.strip() for item in args.scenes.split(",") if item.strip()
    ]
    report = {
        scene: _summarise_subset(
            args.data_root,
            scene,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            neighbour_radius=args.neighbour_radius,
        )
        for scene in scenes
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
