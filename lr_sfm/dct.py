import random
import numpy as np
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s: int = 42) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


_TIME_BASIS = None


def set_time_basis(basis) -> None:
    """替换时间轴上的正交基（默认 DCT）。

    ``basis``: [T, T]，列为按重要性排序的正交基向量（如训练集 PCA）。
    设为 None 恢复 DCT。该基是全局的，必须在 ``prepare_*`` 之前调用，
    以保证训练/评估用的系数统计来自同一基。
    """
    global _TIME_BASIS
    if basis is None:
        _TIME_BASIS = None
        return
    b = torch.as_tensor(basis).float().cpu()
    q, _ = torch.linalg.qr(b)
    # 统一符号：每列绝对值最大的分量为正
    idx = q.abs().argmax(dim=0)
    sign = torch.sign(q[idx, torch.arange(q.shape[1])])
    sign[sign == 0] = 1.0
    _TIME_BASIS = (q * sign).to(device)


def get_time_basis():
    return _TIME_BASIS


def dct_1d(x: torch.Tensor) -> torch.Tensor:
    """Type-II DCT along the time axis. x: [..., T, D] -> [..., T, D]."""
    if _TIME_BASIS is not None:
        N = x.shape[-2]
        b = _TIME_BASIS[:N].to(device=x.device, dtype=x.dtype)
        orig = x.shape
        flat = x.reshape(-1, N, orig[-1])
        return torch.einsum("bnd,nm->bmd", flat, b).reshape(
            *orig[:-2], b.shape[1], orig[-1]
        )
    N = x.shape[-2]
    n = torch.arange(N, device=x.device, dtype=x.dtype)
    k = n.unsqueeze(0)
    n = n.unsqueeze(1)
    cos_basis = torch.cos(np.pi * (n + 0.5) * k / N)
    orig = x.shape
    x_flat = x.reshape(-1, N, orig[-1])
    return torch.einsum("btn,tm->bmn", x_flat, cos_basis).reshape(orig)


def idct_1d(X: torch.Tensor) -> torch.Tensor:
    """Inverse Type-II DCT along the spectral axis."""
    if _TIME_BASIS is not None:
        M = X.shape[-2]
        b = _TIME_BASIS[:M].to(device=X.device, dtype=X.dtype)
        orig = X.shape
        flat = X.reshape(-1, M, orig[-1])
        return torch.einsum("bmd,nm->bnd", flat, b).reshape(
            *orig[:-2], b.shape[0], orig[-1]
        )
    N = X.shape[-2]
    n = torch.arange(N, device=X.device, dtype=X.dtype)
    k = n.unsqueeze(0)
    n = n.unsqueeze(1)
    cos_basis = torch.cos(np.pi * (n + 0.5) * k / N)
    cos_basis[:, 0] *= 0.5
    orig = X.shape
    X_flat = X.reshape(-1, N, orig[-1])
    return (torch.einsum("bkn,tk->btn", X_flat, cos_basis) * (2.0 / N)).reshape(orig)


def dct_basis_matrix(frames: int) -> torch.Tensor:
    """正交 DCT-II 基矩阵，列向量为单位正交基。

    ``B[t, m] = scale_m * cos(pi * (t + 0.5) * m / frames)``，
    其中 ``scale_0 = sqrt(1/T)``、``scale_m = sqrt(2/T)``（m>0）。
    返回 ``[T, T]``，满足 ``B^T B = I``，可作为可学习正交基的初始化。
    """
    t = torch.arange(frames, dtype=torch.float64)
    m = torch.arange(frames, dtype=torch.float64)
    basis = torch.cos(np.pi * (t[:, None] + 0.5) * m[None, :] / frames)
    scale = torch.full((frames,), (2.0 / frames) ** 0.5, dtype=torch.float64)
    scale[0] = (1.0 / frames) ** 0.5
    return (basis * scale[None, :]).float()


def orthogonalize(mat: torch.Tensor) -> torch.Tensor:
    """用 QR 分解把方阵投影回正交矩阵（列正交）。

    通过对 R 的对角元做符号校正，使结果在数值上尽量接近输入；
    若输入本身正交，则输出等价于输入。
    """
    q, r = torch.linalg.qr(mat)
    sign = torch.diagonal(r).sign()
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return q * sign.unsqueeze(0)


def fit_dct_high_linear(low_dct: torch.Tensor, high_dct: torch.Tensor, ridge: float = 1e-4) -> torch.Tensor:
    """Fit a train-only ridge map from retained DCT modes to omitted modes."""
    x = low_dct.reshape(-1, low_dct.shape[-2] * low_dct.shape[-1]).float()
    y = high_dct.reshape(-1, high_dct.shape[-2] * high_dct.shape[-1]).float()
    x = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)], dim=-1)
    eye = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    eye[-1, -1] = 0.0
    return torch.linalg.solve(x.T @ x + ridge * eye, x.T @ y).detach()


def complete_dct_high_modes(
    low_dct: torch.Tensor,
    mean_high: torch.Tensor | None = None,
    linear_weight: torch.Tensor | None = None,
    full_frames: int | None = None,
) -> torch.Tensor:
    """Append omitted DCT modes with zero, train-mean, or linear padding."""
    if full_frames is None:
        if mean_high is None:
            return low_dct
        full_frames = low_dct.shape[-2] + mean_high.shape[-2]
    high_frames = full_frames - low_dct.shape[-2]
    if high_frames <= 0:
        return low_dct

    if linear_weight is not None:
        weight = linear_weight.to(device=low_dct.device, dtype=low_dct.dtype)
        x = low_dct.reshape(-1, low_dct.shape[-2] * low_dct.shape[-1])
        x = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)], dim=-1)
        high = (x @ weight).reshape(*low_dct.shape[:-2], high_frames, low_dct.shape[-1])
        return torch.cat([low_dct, high], dim=-2)

    if mean_high is None:
        high = low_dct.new_zeros(*low_dct.shape[:-2], high_frames, low_dct.shape[-1])
    else:
        high = mean_high.to(device=low_dct.device, dtype=low_dct.dtype)
        high = high.reshape(*([1] * (low_dct.dim() - 2)), high.shape[-2], high.shape[-1])
        high = high.expand(*low_dct.shape[:-2], high.shape[-2], high.shape[-1])
    return torch.cat([low_dct, high], dim=-2)
