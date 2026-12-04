"""配置模块：默认值、实验参数、算法配置与统一数据结构。

配置对象（Config）本身仅依赖标准库 dataclass，可在任意模块中轻量复用；
数据结构（DataSet/FitResult）仅在类型标注处引用 torch.Tensor。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, List, Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# 常量定义
# ---------------------------------------------------------------------------
METHOD_LSM = "LSM"
METHOD_GD = "GD"
METHOD_RANSAC = "RANSAC"
ALL_METHODS = (METHOD_LSM, METHOD_GD, METHOD_RANSAC)

# 误差曲线类型键
CURVE_NOISE = "noise"            # 高斯噪声强度扫描
CURVE_RATIO = "ratio"            # 离群点比例扫描
CURVE_DEVIATION = "deviation"    # 离群点偏离程度扫描
CURVE_SAMPLES = "samples"        # 样本数量扫描（可选）
CURVE_GD = "gd_convergence"      # GD 收敛曲线（训练 MSE）

CURVE_LABELS = {
    CURVE_NOISE: "噪声",
    CURVE_RATIO: "离群比例",
    CURVE_DEVIATION: "偏离程度",
    CURVE_SAMPLES: "样本数量",
    CURVE_GD: "GD收敛",
}

# 各算法在图表中使用的颜色 / 线型（与绘图规范一致）
METHOD_STYLE = {
    METHOD_LSM: dict(color="#1f77b4", linestyle="--", label="Least Squares"),
    METHOD_GD: dict(color="#9467bd", linestyle=":", label="Gradient Descent"),
    METHOD_RANSAC: dict(color="#2ca02c", linestyle="-", label="RANSAC"),
}


# ---------------------------------------------------------------------------
# 实验配置
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """一次完整实验（拟合 + 误差曲线）所使用的参数快照。"""
    # 理想直线参数
    k_true: float = 2.0
    b_true: float = 1.0
    x_min: float = -10.0
    x_max: float = 10.0

    # 数据生成参数
    n_samples: int = 200
    sigma: float = 1.0
    outlier_ratio: float = 0.20     # 内部使用小数，界面显示百分比
    deviation: float = 15.0
    seed: int = 42

    # 算法与实验设置
    method: str = METHOD_LSM
    include_outliers: bool = True
    compare_all: bool = False
    curve_type: str = CURVE_NOISE
    repeats: int = 20

    # 高级设置（GD / RANSAC）
    lr: float = 0.05
    gd_max_iter: int = 2000
    gd_tol: float = 1e-8
    ransac_max_trials: int = 200
    ransac_threshold: Optional[float] = None   # None 表示按 2.5*sigma 自适应

    def clone(self) -> "Config":
        return Config(**asdict(self))

    def methods_to_show(self) -> Tuple[str, ...]:
        """根据 compare_all 开关返回需要展示 / 参与误差曲线的算法列表。"""
        if self.compare_all:
            return ALL_METHODS
        return (self.method,)


# ---------------------------------------------------------------------------
# 数据与结果结构
# ---------------------------------------------------------------------------
@dataclass
class DataSet:
    """二维直线拟合数据集。数值数组统一为 torch.Tensor(float64)。"""
    x: torch.Tensor              # 横坐标，长度 N
    y_true: torch.Tensor         # 理想直线纵坐标
    y_noisy: torch.Tensor        # 仅含高斯噪声的纵坐标
    y_obs: torch.Tensor          # 最终观测纵坐标（含离群点偏移）
    outlier_mask: torch.Tensor   # torch.bool，True 表示人工注入的离群点
    seed: int

    # 基础随机量（用于改变 sigma / D / p 时复用相同扰动，保证公平）
    noise_z: Optional[torch.Tensor] = None
    perm: Optional[torch.Tensor] = None
    sign: Optional[torch.Tensor] = None
    uniform_u: Optional[torch.Tensor] = None

    @property
    def n(self) -> int:
        return int(self.x.numel())

    @property
    def n_outliers(self) -> int:
        return int(self.outlier_mask.sum().item())


@dataclass
class FitResult:
    """统一拟合结果结构。"""
    method: str
    k: float = 0.0
    b: float = 0.0
    success: bool = False
    message: str = ""
    loss_history: Optional[List[float]] = None     # GD 迭代损失，其余算法为 None
    inlier_mask: Optional[torch.Tensor] = None     # RANSAC 内点掩码（bool）
    iterations: int = 0
    elapsed_ms: float = 0.0


@dataclass
class Metrics:
    """统一评价指标。

    train_mse 为“训练 MSE”（拟合线与参与拟合的含噪观测数据之间的误差）；
    rmse / mse / mae 为“真实直线误差”（拟合线与无噪声真实模型之间的误差）。
    二者含义不同，严禁混用。
    """
    mse: float = float("nan")
    rmse: float = float("nan")
    mae: float = float("nan")
    ek: float = float("nan")       # |k_hat - k_true|
    eb: float = float("nan")       # |b_hat - b_true|
    train_mse: float = float("nan")
    n_used: int = 0                # 参与拟合的有效样本数


@dataclass
class ExperimentResult:
    """控制变量 / 重复实验结果，供误差曲线绘制。"""
    curve_type: str
    x_values: Any                  # 一维数组（numpy，用于绘图）
    methods: List[str] = field(default_factory=list)
    means: dict = field(default_factory=dict)          # method -> np.ndarray
    stds: dict = field(default_factory=dict)           # method -> np.ndarray
    valid_counts: dict = field(default_factory=dict)   # method -> np.ndarray（有效实验数）
    fail_counts: dict = field(default_factory=dict)    # method -> np.ndarray（失败实验数）
    current_value: Optional[float] = None              # 用于竖直参考线
    x_label: str = ""
    note: str = ""                                    # 固定条件说明
