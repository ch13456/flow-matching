"""Build an anchor trajectory bank from training GT futures (k-means).

Anchors live in the same heading-aligned, last-observation-relative frame as
``train_pred_rel`` (meters), so the model can turn their DCT into flow-matching
initial states directly.
"""
import argparse
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from lr_sfm import prepare_ethucy


def kmeans(x: torch.Tensor, k: int, iters: int = 100, seed: int = 42):
    """k-means++ over rows of ``x``; returns (centers, counts) sorted by count."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    n = x.shape[0]
    first = torch.randint(0, n, (1,), generator=g, device=x.device)
    centers = [x[first]]
    mind = (x - x[first]).square().sum(-1)
    for _ in range(1, k):
        # D^2 采样：概率正比于到最近中心的平方距离
        idx = torch.multinomial(mind / mind.sum().clamp_min(1e-12), 1,
                                generator=g)
        centers.append(x[idx])
        dist = (x - x[idx]).square().sum(-1)
        mind = torch.minimum(mind, dist)
    centers = torch.cat(centers, 0)

    for _ in range(iters):
        assign = torch.cdist(x, centers).argmin(1)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, assign, x)
        counts = torch.zeros(k, device=x.device)
        counts.index_add_(0, assign, torch.ones(n, device=x.device))
        new_centers = sums / counts.clamp_min(1.0)[:, None]
        shift = (new_centers - centers).norm()
        centers = new_centers
        if shift < 1e-4:
            break

    assign = torch.cdist(x, centers).argmin(1)
    counts = torch.bincount(assign, minlength=k)
    order = counts.argsort(descending=True)
    return centers[order], counts[order]


def turn_angle(futures: torch.Tensor) -> torch.Tensor:
    """带符号的转角（弧度）：未来首段与末段位移的夹角，左正右负。"""
    step = torch.diff(futures, dim=1)
    head, tail = step[:, -1], step[:, 0]
    cos = (head * tail).sum(-1) / (
        head.norm(dim=-1) * tail.norm(dim=-1) + 1e-6
    )
    cross = head[..., 1] * tail[..., 0] - head[..., 0] * tail[..., 1]
    return torch.sign(cross) * torch.acos(cos.clamp(-1.0, 1.0))


def farthest_point(
    points: torch.Tensor, count: int, seed: int = 42
) -> torch.Tensor:
    """Pick ``count`` centers that are maximally spread out."""
    n = points.shape[0]
    if count >= n:
        return points
    generator = torch.Generator(device=points.device).manual_seed(seed)
    first = torch.randint(
        0, n, (1,), generator=generator, device=points.device
    )
    picked = [first]
    distance = (points - points[first]).square().sum(-1)
    for _ in range(count - 1):
        index = distance.argmax()
        picked.append(index.reshape(1))
        new_distance = (points - points[index]).square().sum(-1)
        distance = torch.minimum(distance, new_distance)
    return points[torch.cat(picked, 0)]


def grid_anchors(
    futures: torch.Tensor, n_len: int, n_turn: int, min_cell: int = 20,
    len_quantiles: str = "", turn_quantiles: str = "",
    len_edges: str = "", symmetrize: bool = True,
):
    """按「长度 × 转角」二维网格取原型，保证左右转与近/远都被覆盖。

    长度与转角的分位点都来自训练集，不使用测试场景信息。
    """
    N, T, _ = futures.shape
    end = futures[:, -1].norm(dim=-1)
    turn = turn_angle(futures)
    if len_edges.strip():
        len_q = torch.tensor(
            [float(x) for x in len_edges.split(",")], device=end.device,
        )
    elif len_quantiles.strip():
        len_q = torch.tensor(
            [float(x) for x in len_quantiles.split(",")], device=end.device,
        )
    else:
        len_q = torch.quantile(
            end, torch.linspace(0, 1, n_len + 1, device=end.device)[1:-1]
        )
    if turn_quantiles.strip():
        turn_q = torch.tensor(
            [float(x) for x in turn_quantiles.split(",")], device=turn.device,
        )
    else:
        turn_q = torch.quantile(
            turn, torch.linspace(0, 1, n_turn + 1, device=turn.device)[1:-1]
        )
    n_len, n_turn = len(len_q) + 1, len(turn_q) + 1
    len_bin = torch.bucketize(end, len_q)
    turn_bin = torch.bucketize(turn, turn_q)

    protos, stats = [], []
    for li in range(n_len):
        for ti in range(n_turn):
            mask = (len_bin == li) & (turn_bin == ti)
            if int(mask.sum()) >= min_cell:
                proto = futures[mask].mean(0)
                note = f"n={int(mask.sum())}"
            else:
                # 样本太少：退化为同长度段里转角最接近的样本原型
                same_len = len_bin == li
                if int(same_len.sum()) == 0:
                    same_len = torch.ones_like(len_bin, dtype=torch.bool)
                center_turn = turn_q[ti] if ti < len(turn_q) else torch.tensor(0.0)
                idx = (turn[same_len] - center_turn).abs().argmin()
                proto = futures[same_len][idx]
                note = "fallback"
            protos.append(proto)
            stats.append((proto[-1].norm().item(), turn_angle(proto[None])[0].item(), note))
    anchors = torch.stack(protos, 0).reshape(n_len, n_turn, T, 2)
    if symmetrize:
        # 左右镜像对称：同长度段里第 i 个转角桶与第 n-1-i 个桶成对平均
        flip = futures.new_tensor([1.0, -1.0])
        mirrored = torch.stack(
            [anchors[:, n_turn - 1 - i] * flip for i in range(n_turn)], dim=1,
        )
        anchors = 0.5 * (anchors + mirrored)
    anchors = anchors.reshape(n_len * n_turn, T, 2)
    for i, (ln, tv) in enumerate(
        (a[-1].norm().item(), turn_angle(a[None])[0].item()) for a in anchors
    ):
        print(f"  anchor {i:2d}: 长度 {ln:5.2f}m 转角 {tv*57.3:6.1f}°", flush=True)
    return anchors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/trajectory_standard")
    ap.add_argument("--scene", default="eth")
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="ckpt/anchors_eth20.pt")
    ap.add_argument("--bucket-edges", default="0,2,4,6,8,100",
                    help="终点距离分桶边界（米），仅在 --bucket-quotas 时使用")
    ap.add_argument("--bucket-quotas", default=None,
                    help="每个桶的锚点数，例如 3,4,5,5,3；缺省则做全局 k-means")
    ap.add_argument("--tail-mode", choices=["kmeans", "extreme"], default="kmeans",
                    help="最后一个桶用 k-means 质心还是按距离分位点取真实样本")
    ap.add_argument("--kmeans-pool", type=int, default=0,
                    help="先聚成多少个候选锚点，再用最远点采样选出 K 个")
    ap.add_argument("--fps-select", type=int, default=0,
                    help="从 k-means-pool 里用最远点采样选多少个")
    ap.add_argument("--preview-func", type=int, default=0,
                    help="仅用于诊断：打印映射到函数后的候选间距（如 6）")
    ap.add_argument("--grid", action="store_true",
                    help="用「长度 × 转角」网格生成锚点（场景无关，覆盖左右转）")
    ap.add_argument("--n-length", type=int, default=4)
    ap.add_argument("--n-turn", type=int, default=5)
    ap.add_argument("--len-quantiles", default="",
                    help="长度分位点，如 0.3,0.55,0.8；缺省用等分位")
    ap.add_argument("--len-edges", default="",
                    help="长度的绝对阈值（米），如 1.5,3.5,6；优先于 --len-quantiles")
    ap.add_argument("--turn-quantiles", default="",
                    help="转角分位点，如 0.1,0.3,0.5,0.7,0.9；缺省用等分位")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    data, _ = prepare_ethucy(
        test_scene=args.scene, data_root=args.data_root, padding="linear",
    )
    futures = data["train_pred_rel"].float()                 # [N,12,2]
    N, T, _ = futures.shape
    print(f"train futures: {N} x {T} x 2", flush=True)

    flat = futures.reshape(N, T * 2)
    if args.grid:
        if args.n_length * args.n_turn != args.K:
            raise ValueError(
                f"n_length*n_turn={args.n_length*args.n_turn} 必须等于 K={args.K}"
            )
        print(f"网格锚点: {args.n_length} 长度 × {args.n_turn} 转角", flush=True)
        anchors = grid_anchors(
            futures, args.n_length, args.n_turn,
            len_quantiles=args.len_quantiles,
            turn_quantiles=args.turn_quantiles,
            len_edges=args.len_edges,
        ).cpu()
    elif args.bucket_quotas:
        # 分桶 k-means：按终点距离分桶并固定配额，保证长尾（8m+）也有锚点
        quotas = [int(x) for x in args.bucket_quotas.split(",") if x.strip()]
        edges = [float(x) for x in args.bucket_edges.split(",") if x.strip()]
        if len(quotas) != len(edges) - 1:
            raise ValueError("bucket-quotas 数量必须等于 bucket-edges 数量减一")
        if sum(quotas) != args.K:
            raise ValueError(f"配额之和 {sum(quotas)} 必须等于 K={args.K}")
        end = futures[:, -1].norm(dim=-1)
        pieces = []
        for qi, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            mask = (end >= lo) & (end < hi)
            count = int(mask.sum())
            if count == 0:
                raise ValueError(f"桶 [{lo},{hi}) 没有样本")
            if count < quotas[qi]:
                raise ValueError(f"桶 [{lo},{hi}) 样本不足：{count} < {quotas[qi]}")
            if qi == len(quotas) - 1 and args.tail_mode == "extreme":
                # 长尾桶用真实样本按终点距离分位点取原型，避免质心把长度平均掉；
                # 并对半做水平镜像，防止长尾锚点整体偏向一侧
                n_pick = (quotas[qi] + 1) // 2
                order = end[mask].argsort()
                rank = (torch.arange(n_pick, device=end.device) + 0.5) / n_pick
                pick = order[(rank * (count - 1)).long()]
                base = flat[mask][pick].reshape(n_pick, T, 2)
                mirrored = base.clone()
                mirrored[..., 1] *= -1
                centers = torch.cat([base, mirrored], 0).reshape(-1, T * 2)
                centers = centers[: quotas[qi]]
            else:
                centers, _ = kmeans(flat[mask], quotas[qi], iters=args.iters,
                                    seed=args.seed + qi)
            print(f"桶 [{lo:>4},{hi:>4}) 样本 {count:5d} -> {quotas[qi]} 个锚点，"
                  f"终点距离 {centers[:, -2:].norm(dim=-1).tolist()}", flush=True)
            pieces.append(centers)
        centers = torch.cat(pieces, 0)
        anchors = centers.reshape(args.K, T, 2).cpu()
    else:
        pool = args.kmeans_pool or args.K
        if pool < args.K:
            raise ValueError(
                f"kmeans-pool={pool} 不能小于 K={args.K}"
            )
        centers, counts = kmeans(flat, pool, iters=args.iters, seed=args.seed)
        if args.fps_select and args.fps_select < pool:
            if args.fps_select != args.K:
                raise ValueError(
                    f"fps-select={args.fps_select} 必须等于 K={args.K}"
                )
            centers = farthest_point(
                centers, args.fps_select, seed=args.seed
            )
        if centers.shape[0] != args.K:
            raise ValueError(
                f"got {centers.shape[0]} anchors but K={args.K}; "
                "set --fps-select to K or adjust --kmeans-pool"
            )
        anchors = centers.reshape(args.K, T, 2).cpu()
        print("anchor counts:", counts.tolist(), flush=True)
    print("anchor end lateral mean: "
          f"{anchors[..., -1, 1].mean().item():.4f} m", flush=True)
    print("anchor end spread (std x/y): "
          f"{anchors[..., -1, 0].std().item():.4f} / "
          f"{anchors[..., -1, 1].std().item():.4f} m", flush=True)
    flat_anchors = anchors.reshape(anchors.shape[0], -1)
    pairwise = torch.cdist(flat_anchors, flat_anchors)
    pairwise.fill_diagonal_(float("inf"))
    nearest = pairwise.min(dim=1).values / (flat_anchors.shape[1] ** 0.5)
    print("anchor nearest-neighbour RMSE: "
          f"min={nearest.min().item():.4f}  "
          f"median={nearest.median().item():.4f}  "
          f"max={nearest.max().item():.4f} m", flush=True)

    if args.preview_func:
        from lr_sfm.model import LRSFM
        func_anchors = LRSFM._anchor_to_function(
            anchors, args.preview_func
        ).detach()
        func_flat = func_anchors.reshape(func_anchors.shape[0], -1)
        func_pairwise = torch.cdist(func_flat, func_flat)
        func_pairwise.fill_diagonal_(float("inf"))
        func_nearest = (
            func_pairwise.min(dim=1).values / (func_flat.shape[1] ** 0.5)
        )
        print("function nearest-neighbour RMSE: "
              f"min={func_nearest.min().item():.4f}  "
              f"median={func_nearest.median().item():.4f}  "
              f"max={func_nearest.max().item():.4f} m", flush=True)
        fit_rmse = (func_anchors - anchors).pow(2).mean(
            dim=(1, 2)
        ).sqrt()
        end_error = (
            func_anchors[..., -1, :] - anchors[..., -1, :]
        ).norm(dim=-1)
        print("function fit RMSE to anchor: "
              f"min={fit_rmse.min().item():.4f}  "
              f"median={fit_rmse.median().item():.4f}  "
              f"max={fit_rmse.max().item():.4f} m", flush=True)
        print("function endpoint error: "
              f"max={end_error.max().item():.6f} m", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(
        {
            "anchors": anchors,
            "K": args.K,
            "selection": (
                "farthest_point"
                if args.fps_select and not args.grid and not args.bucket_quotas
                else "grid" if args.grid
                else "bucket_kmeans" if args.bucket_quotas
                else "kmeans"
            ),
            "nearest_rmse_m": nearest,
        },
        args.out,
    )
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
