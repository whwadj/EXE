"""误差分析模块：统一评价指标、重复实验与控制变量实验。

核心数值计算使用 PyTorch 张量；仅在返回绘图所需数组时才转为 NumPy。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from config import (
    Config, DataSet, FitResult, Metrics, ExperimentResult,
    METHOD_GD,
    CURVE_NOISE, CURVE_RATIO, CURVE_DEVIATION, CURVE_SAMPLES, CURVE_GD,
)
from data_generator import generate_data, filter_data
from fitting import fit_line, least_squares_fit

# 固定评估网格点数（与样本数 N 无关，保证不同 N 下误差可比）
_EVAL_POINTS = 200

# 批量实验随机流与主数据流（seed）分离的固定偏移
_BATCH_SEED_OFFSET = 10_000


@dataclass
class ComputeBundle:
    """一次“更新拟合”计算的完整结果，供 GUI 主线程绘图使用。"""
    config: Config
    dataset: DataSet
    x_fit: torch.Tensor
    y_fit: torch.Tensor
    fit_indices: torch.Tensor
    results: Dict[str, FitResult] = field(default_factory=dict)      # method -> FitResult
    metrics: Dict[str, Metrics] = field(default_factory=dict)        # method -> Metrics
    reference: Optional[FitResult] = None                            # 无离群点 LSM 参考线
    experiment: Optional[ExperimentResult] = None


# ---------------------------------------------------------------------------
# 统一评价指标
# ---------------------------------------------------------------------------
def calculate_metrics(k: float, b: float, x_fit: torch.Tensor, y_fit: torch.Tensor,
                      config: Config) -> Metrics:
    """在固定评估网格上计算拟合线与真实直线的误差，并额外给出训练 MSE。"""
    x_eval = torch.linspace(config.x_min, config.x_max, _EVAL_POINTS, dtype=torch.float64)
    y_true_eval = config.k_true * x_eval + config.b_true
    y_pred_eval = k * x_eval + b

    mse = ((y_pred_eval - y_true_eval) ** 2).mean()
    rmse = mse.sqrt()
    mae = (y_pred_eval - y_true_eval).abs().mean()
    ek = abs(k - config.k_true)
    eb = abs(b - config.b_true)

    n_used = int(x_fit.numel())
    train_mse = float("nan")
    if n_used > 0:
        train_mse = float(((k * x_fit + b - y_fit) ** 2).mean().item())

    return Metrics(
        mse=float(mse.item()),
        rmse=float(rmse.item()),
        mae=float(mae.item()),
        ek=float(ek),
        eb=float(eb),
        train_mse=train_mse,
        n_used=n_used,
    )


# ---------------------------------------------------------------------------
# 控制变量扫描配置
# ---------------------------------------------------------------------------
def _scan_values(curve_type: str, config: Config) -> Tuple[torch.Tensor, str, str]:
    """返回 (扫描值张量, 参数名, 横坐标标签)。"""
    if curve_type == CURVE_NOISE:
        return torch.linspace(0.0, 5.0, 21, dtype=torch.float64), "sigma", "Gaussian noise sigma"
    if curve_type == CURVE_RATIO:
        return torch.linspace(0.0, 0.6, 21, dtype=torch.float64), "outlier_ratio", "Outlier ratio"
    if curve_type == CURVE_DEVIATION:
        return torch.linspace(0.0, 25.0, 21, dtype=torch.float64), "deviation", "Outlier deviation D"
    if curve_type == CURVE_SAMPLES:
        vals = [20, 50, 100, 200, 500, 1000, 2000]
        return torch.tensor(vals, dtype=torch.float64), "n_samples", "Number of samples N"
    raise ValueError(f"未知曲线类型: {curve_type}")


def _fixed_note(config: Config, scanned_param: str) -> str:
    """给出扫描时固定条件的说明文字。"""
    parts = [f"k={config.k_true:g}", f"b={config.b_true:g}"]
    if scanned_param != "n_samples":
        parts.append(f"N={config.n_samples}")
    if scanned_param != "sigma":
        parts.append(f"sigma={config.sigma:g}")
    if scanned_param != "outlier_ratio":
        parts.append(f"p={config.outlier_ratio:.0%}")
    if scanned_param != "deviation":
        parts.append(f"D={config.deviation:g}")
    parts.append(f"include_outliers={config.include_outliers}")
    parts.append(f"T={config.repeats}")
    return "Fixed: " + ", ".join(parts)


# ---------------------------------------------------------------------------
# 控制变量 + 重复实验
# ---------------------------------------------------------------------------
def run_experiment(config: Config, methods: Tuple[str, ...], seed: int) -> ExperimentResult:
    """对当前 curve_type 执行控制变量扫描与 T 次重复实验。

    每个扫描值、每次重复：三种算法共享相同观测数据；N 不变时复用该重复
    编号的基础随机量。返回均值、标准差、有效实验数与失败实验数。
    """
    curve_type = config.curve_type
    scan_values, param, x_label = _scan_values(curve_type, config)
    T = int(config.repeats)
    S = int(scan_values.numel())

    rmse = {m: torch.full((T, S), float("nan"), dtype=torch.float64) for m in methods}
    fail = {m: torch.zeros(S, dtype=torch.int64) for m in methods}

    for t in range(T):
        rep_seed = int(seed) + _BATCH_SEED_OFFSET + t
        for si in range(S):
            conf = config.clone()
            if param == "n_samples":
                setattr(conf, param, int(scan_values[si].item()))
            else:
                setattr(conf, param, float(scan_values[si].item()))

            data = generate_data(conf, rep_seed)
            xf, yf, _ = filter_data(data, conf.include_outliers)
            for m in methods:
                res = fit_line(m, xf, yf, conf, rep_seed)
                if res.success:
                    met = calculate_metrics(res.k, res.b, xf, yf, conf)
                    rmse[m][t, si] = met.rmse
                else:
                    fail[m][si] += 1

    means: Dict[str, np.ndarray] = {}
    stds: Dict[str, np.ndarray] = {}
    valid_counts: Dict[str, np.ndarray] = {}
    fail_counts: Dict[str, np.ndarray] = {}

    for m in methods:
        valid = (~rmse[m].isnan()).sum(dim=0)          # (S,)
        mean = torch.nanmean(rmse[m], dim=0)           # (S,)
        centered = rmse[m] - mean.unsqueeze(0)         # (T, S)
        var = torch.nanmean(centered * centered, dim=0)
        std = var.sqrt()

        # 无有效结果的扫描位置置为 NaN（绘图时显示缺失）
        mean = torch.where(valid > 0, mean, torch.tensor(float("nan"), dtype=torch.float64))
        std = torch.where(valid > 0, std, torch.tensor(float("nan"), dtype=torch.float64))

        means[m] = mean.detach().cpu().numpy()
        stds[m] = std.detach().cpu().numpy()
        valid_counts[m] = valid.detach().cpu().numpy()
        fail_counts[m] = fail[m].detach().cpu().numpy()

    # 用于误差曲线上的竖直参考线（当前参数值）
    if param == "n_samples":
        current_value = float(config.n_samples)
    else:
        current_value = float(getattr(config, param))

    return ExperimentResult(
        curve_type=curve_type,
        x_values=scan_values.detach().cpu().numpy(),
        methods=list(methods),
        means=means,
        stds=stds,
        valid_counts=valid_counts,
        fail_counts=fail_counts,
        current_value=current_value,
        x_label=x_label,
        note=_fixed_note(config, param),
    )


# ---------------------------------------------------------------------------
# GD 收敛曲线
# ---------------------------------------------------------------------------
def _gd_convergence_experiment(result: FitResult) -> ExperimentResult:
    """把 GD 的 loss_history 包装成 ExperimentResult（纵坐标为训练 MSE）。"""
    if result.loss_history:
        xs = np.arange(len(result.loss_history), dtype=float)
        ys = np.asarray(result.loss_history, dtype=float)
    else:
        xs = np.asarray([], dtype=float)
        ys = np.asarray([], dtype=float)
    return ExperimentResult(
        curve_type=CURVE_GD,
        x_values=xs,
        methods=[METHOD_GD],
        means={METHOD_GD: ys},
        stds={},
        valid_counts={},
        fail_counts={},
        current_value=None,
        x_label="Iteration",
        note=f"GD training MSE (k={result.k:.4g}, b={result.b:.4g})",
    )


# ---------------------------------------------------------------------------
# 一次完整计算
# ---------------------------------------------------------------------------
def compute_all(config: Config) -> ComputeBundle:
    """生成数据、筛选、拟合、计算指标，并运行误差曲线实验。

    该函数不涉及 GUI / Matplotlib，可安全地在工作线程中执行。
    """
    dataset = generate_data(config, config.seed)
    x_fit, y_fit, fit_indices = filter_data(dataset, config.include_outliers)

    bundle = ComputeBundle(
        config=config,
        dataset=dataset,
        x_fit=x_fit,
        y_fit=y_fit,
        fit_indices=fit_indices,
    )

    methods = config.methods_to_show()
    for m in methods:
        res = fit_line(m, x_fit, y_fit, config, config.seed)
        bundle.results[m] = res
        if res.success:
            bundle.metrics[m] = calculate_metrics(res.k, res.b, x_fit, y_fit, config)

    # 无离群点 LSM 参考线（仅在“包含离群点”且确实存在离群点时计算）
    if config.include_outliers and dataset.n_outliers > 0:
        xc = dataset.x[~dataset.outlier_mask]
        yc = dataset.y_obs[~dataset.outlier_mask]
        ref = least_squares_fit(xc, yc)
        ref.method = "LSM (no outliers)"
        bundle.reference = ref

    # 误差曲线
    if config.curve_type == CURVE_GD:
        gd_res = bundle.results.get(METHOD_GD)
        if gd_res is None:
            gd_res = fit_line(METHOD_GD, x_fit, y_fit, config, config.seed)
            bundle.results[METHOD_GD] = gd_res
            if gd_res.success:
                bundle.metrics[METHOD_GD] = calculate_metrics(
                    gd_res.k, gd_res.b, x_fit, y_fit, config)
        bundle.experiment = _gd_convergence_experiment(gd_res)
    else:
        bundle.experiment = run_experiment(config, methods, config.seed)

    return bundle
