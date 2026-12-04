"""拟合模块：自主实现最小二乘法（LSM）、梯度下降法（GD）与 RANSAC。

统一输入 x_fit、y_fit（torch.Tensor, float64, 同设备），输出 FitResult。
三种算法均不调用任何封装好的回归模型。
"""
from __future__ import annotations

import time
from typing import Optional

import torch

from config import Config, FitResult, METHOD_LSM, METHOD_GD, METHOD_RANSAC

_EPS = 1e-12


def _float_tensor(x: torch.Tensor) -> torch.Tensor:
    """确保输入为 float64 且与 CPU 连续，避免 dtype/device 不一致。"""
    return x.detach().to(device="cpu", dtype=torch.float64).contiguous()


# ---------------------------------------------------------------------------
# 最小二乘法（解析解）
# ---------------------------------------------------------------------------
def least_squares_fit(x: torch.Tensor, y: torch.Tensor) -> FitResult:
    t0 = time.perf_counter()
    x = _float_tensor(x)
    y = _float_tensor(y)
    n = int(x.numel())

    if n < 2:
        return FitResult(METHOD_LSM, 0.0, 0.0, False,
                         f"样本数量不足（{n}<2），无法拟合",
                         elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    x_mean = x.mean()
    y_mean = y.mean()
    numerator = ((x - x_mean) * (y - y_mean)).sum()
    denominator = ((x - x_mean) ** 2).sum()

    if denominator.abs().item() < _EPS:
        return FitResult(METHOD_LSM, 0.0, 0.0, False,
                         "横坐标方差接近零，无法确定斜率",
                         elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    k = (numerator / denominator).item()
    b = (y_mean - k * x_mean).item()
    return FitResult(METHOD_LSM, float(k), float(b), True, "解析求解成功",
                     elapsed_ms=(time.perf_counter() - t0) * 1000.0)


# ---------------------------------------------------------------------------
# 梯度下降法（PyTorch autograd + 手动参数更新 / 梯度清零 / 收敛判断）
# ---------------------------------------------------------------------------
def gradient_descent_fit(
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float = 0.05,
    max_iter: int = 2000,
    tol: float = 1e-8,
) -> FitResult:
    t0 = time.perf_counter()
    x = _float_tensor(x)
    y = _float_tensor(y)
    n = int(x.numel())

    if n < 2:
        return FitResult(METHOD_GD, 0.0, 0.0, False,
                         f"样本数量不足（{n}<2），无法拟合",
                         elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    # 横坐标标准化，x' = (x - mu) / s
    mu = x.mean()
    s = x.std(unbiased=False)
    if s.item() < _EPS:
        return FitResult(METHOD_GD, 0.0, 0.0, False,
                         "横坐标方差接近零，无法确定斜率",
                         elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    xs = (x - mu) / s

    # 标准化空间中 y = a*x' + c，初始 a=c=0
    a = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    c = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)

    loss_history = []
    converged = False
    message = "达到最大迭代次数（未完全收敛）"
    iters = 0

    for i in range(int(max_iter)):
        pred = a * xs + c
        loss = ((pred - y) ** 2).mean()

        if not torch.isfinite(loss):
            message = "损失发散（非有限值），GD 失败"
            a.requires_grad_(False)
            c.requires_grad_(False)
            return FitResult(METHOD_GD, 0.0, 0.0, False, message,
                             loss_history=loss_history, iterations=i + 1,
                             elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        loss_history.append(float(loss.item()))

        # 梯度清零（防止累积）
        if a.grad is not None:
            a.grad.zero_()
        if c.grad is not None:
            c.grad.zero_()

        loss.backward()
        grad_a = a.grad
        grad_c = c.grad
        grad_norm = torch.sqrt(grad_a * grad_a + grad_c * grad_c)

        # 手动参数更新（不经过优化器）
        with torch.no_grad():
            a -= lr * grad_a
            c -= lr * grad_c

        iters = i + 1
        if float(grad_norm.item()) < float(tol):
            converged = True
            message = f"已收敛（迭代 {iters} 次）"
            break

    if not converged:
        # 最后一次迭代后仍未达到容差：若梯度范数仍大则提示未收敛
        message = f"达到最大迭代次数（{max_iter}），梯度范数未达容差 {tol:g}"

    with torch.no_grad():
        a_val = float(a.item())
        c_val = float(c.item())
    k = a_val / s.item()
    b = c_val - a_val * mu.item() / s.item()

    return FitResult(METHOD_GD, float(k), float(b), True, message,
                     loss_history=loss_history, iterations=iters,
                     elapsed_ms=(time.perf_counter() - t0) * 1000.0)


# ---------------------------------------------------------------------------
# RANSAC（随机采样一致性）
# ---------------------------------------------------------------------------
def ransac_fit(
    x: torch.Tensor,
    y: torch.Tensor,
    threshold: float,
    max_trials: int = 200,
    rng: Optional[torch.Generator] = None,
) -> FitResult:
    t0 = time.perf_counter()
    x = _float_tensor(x)
    y = _float_tensor(y)
    n = int(x.numel())

    if n < 2:
        return FitResult(METHOD_RANSAC, 0.0, 0.0, False,
                         f"样本数量不足（{n}<2），无法拟合",
                         elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    rng = rng or torch.Generator(device="cpu")

    best_inliers = None
    best_n = -1
    best_k = 0.0
    best_b = 0.0
    best_mse = float("inf")
    valid_trials = 0

    for _ in range(int(max_trials)):
        idx = torch.randperm(n, generator=rng)[:2]
        x1, x2 = x[idx[0]].item(), x[idx[1]].item()
        if abs(x2 - x1) < _EPS:
            continue  # 两点横坐标差接近零，跳过该次采样
        valid_trials += 1

        y1, y2 = y[idx[0]].item(), y[idx[1]].item()
        k = (y2 - y1) / (x2 - x1)
        b = y1 - k * x1

        residuals = (y - (k * x + b)).abs()
        inliers = residuals <= float(threshold)
        n_in = int(inliers.sum().item())

        if n_in >= 2:
            in_mse = float(((y[inliers] - (k * x[inliers] + b)) ** 2).mean().item())
        else:
            in_mse = float("inf")

        # 内点数最多者优先；相同内点数时取内点 MSE 更小者
        if n_in > best_n or (n_in == best_n and n_in >= 2 and in_mse < best_mse):
            best_n = n_in
            best_k = k
            best_b = b
            best_mse = in_mse
            best_inliers = inliers

    if best_inliers is None or best_n < 2:
        return FitResult(METHOD_RANSAC, 0.0, 0.0, False,
                         "RANSAC 未找到有效候选模型",
                         iterations=valid_trials,
                         elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    # 使用最佳内点集合，通过自主 LSM 重新拟合
    refit = least_squares_fit(x[best_inliers], y[best_inliers])
    if not refit.success:
        refit.method = METHOD_RANSAC
        refit.iterations = valid_trials
        refit.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return refit

    # 基于最终模型重新计算全体样本的内点掩码
    residuals = (y - (refit.k * x + refit.b)).abs()
    inlier_mask = residuals <= float(threshold)

    return FitResult(
        METHOD_RANSAC,
        refit.k,
        refit.b,
        True,
        f"RANSAC 成功（内点 {int(inlier_mask.sum().item())}/{n}）",
        loss_history=None,
        inlier_mask=inlier_mask,
        iterations=valid_trials,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# 统一调用
# ---------------------------------------------------------------------------
def fit_line(method: str, x: torch.Tensor, y: torch.Tensor, config: Config,
             seed: int) -> FitResult:
    """根据方法名调用对应算法。

    RANSAC 使用独立、可复现的随机数流（与数据生成、批量实验的随机流分离）。
    """
    if method == METHOD_LSM:
        return least_squares_fit(x, y)
    if method == METHOD_GD:
        return gradient_descent_fit(x, y, config.lr, config.gd_max_iter, config.gd_tol)
    if method == METHOD_RANSAC:
        threshold = config.ransac_threshold
        if threshold is None:
            threshold = max(0.1, 2.5 * config.sigma)
        rng = torch.Generator(device="cpu").manual_seed(int(seed) + 1_000_003)
        return ransac_fit(x, y, threshold, config.ransac_max_trials, rng)
    raise ValueError(f"未知拟合方法: {method}")
