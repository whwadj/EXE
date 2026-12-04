"""数据生成模块：理想数据、高斯噪声、离群点及标签。

随机性通过 torch.Generator 统一管理，确保：
  - 相同 (seed, N) 复用相同的基础随机量；
  - 改变 sigma 或 D 仅缩放对应基础随机量；
  - 改变 p 仅从固定随机排列中选取前 N_out 个索引；
  - 改变 N 或 seed 才重新生成基础随机量。
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Tuple

import torch

from config import Config, DataSet

# 缓存基础随机量，键为 (seed, n_samples)。限制大小避免长会话内存膨胀。
_MAX_CACHE = 256
_draws_cache: "OrderedDict[Tuple[int, int], _BaseDraws]" = OrderedDict()


class _BaseDraws:
    """一次数据生成所需的基础随机量（与 sigma / D / p 解耦）。"""

    __slots__ = ("seed", "n", "noise_z", "perm", "sign", "uniform_u")

    def __init__(self, seed: int, n: int) -> None:
        rng = torch.Generator(device="cpu").manual_seed(seed)
        self.seed = seed
        self.n = n
        # 标准正态噪声（sigma=0 时不被使用）
        self.noise_z = torch.randn(n, generator=rng, dtype=torch.float64)
        # 无放回选取离群点索引的固定随机排列
        self.perm = torch.randperm(n, generator=rng)
        # 偏移方向 s_i ∈ {-1, +1}
        s = torch.randint(0, 2, (n,), generator=rng).to(torch.float64)
        self.sign = 2.0 * s - 1.0
        # 偏移系数 u_i ∈ [1, 2]
        self.uniform_u = 1.0 + torch.rand(n, generator=rng, dtype=torch.float64)


def get_base_draws(n: int, seed: int) -> _BaseDraws:
    """按 (seed, n) 返回缓存的基础随机量，不存在则生成并缓存。"""
    key = (int(seed), int(n))
    draws = _draws_cache.get(key)
    if draws is None:
        draws = _BaseDraws(int(seed), int(n))
        _draws_cache[key] = draws
        if len(_draws_cache) > _MAX_CACHE:
            _draws_cache.popitem(last=False)
    return draws


def clear_draws_cache() -> None:
    _draws_cache.clear()


def generate_data(config: Config, seed: int) -> DataSet:
    """依据配置生成完整数据集。

    遵循规格：
      - x 均匀分布于 [x_min, x_max]；
      - y_noisy = y_true + sigma * z；
      - 离群点仅修改纵坐标，不额外增加点；
      - 离群点偏移 = sign * D * u，u ∈ [1,2]；
      - D=0 时“标记离群点”与实际异常点应区分。
    """
    n = int(config.n_samples)
    draws = get_base_draws(n, seed)

    x = torch.linspace(config.x_min, config.x_max, n, dtype=torch.float64)
    y_true = config.k_true * x + config.b_true
    y_noisy = y_true + config.sigma * draws.noise_z

    y_obs = y_noisy.clone()
    outlier_mask = torch.zeros(n, dtype=torch.bool)

    n_out = int(n * config.outlier_ratio)  # floor
    if n_out > 0:
        idx = draws.perm[:n_out]
        y_obs[idx] = y_obs[idx] + draws.sign[idx] * config.deviation * draws.uniform_u[idx]
        outlier_mask[idx] = True

    return DataSet(
        x=x,
        y_true=y_true,
        y_noisy=y_noisy,
        y_obs=y_obs,
        outlier_mask=outlier_mask,
        seed=int(seed),
        noise_z=draws.noise_z,
        perm=draws.perm,
        sign=draws.sign,
        uniform_u=draws.uniform_u,
    )


def filter_data(dataset: DataSet, include_outliers: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按用户选择返回参与拟合的 (x_fit, y_fit, 原始索引)。

    排除离群点仅排除人工标记点，仍保留高斯噪声，绝不使用 y_true 替代含噪数据。
    """
    if include_outliers:
        mask = torch.ones(dataset.n, dtype=torch.bool)
    else:
        mask = ~dataset.outlier_mask

    indices = torch.nonzero(mask, as_tuple=False).flatten()
    return dataset.x[mask], dataset.y_obs[mask], indices
