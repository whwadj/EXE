"""生成实验一所需 8 张误差曲线图（LSM/GD × 噪声/离群比例/偏离程度/样本数量）。

直接调用本项目 evaluation.run_experiment + visualization.plot_error_curve，
重复次数 T=50，其余参数默认。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    Config, METHOD_LSM, METHOD_GD,
    CURVE_NOISE, CURVE_RATIO, CURVE_DEVIATION, CURVE_SAMPLES,
)
from evaluation import run_experiment
from visualization import plot_error_curve

BUILD = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BUILD, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

matplotlib.rcParams["axes.unicode_minus"] = False

METHODS = [("LSM", METHOD_LSM), ("GD", METHOD_GD)]
CURVES = [
    ("noise", CURVE_NOISE),
    ("ratio", CURVE_RATIO),
    ("deviation", CURVE_DEVIATION),
    ("samples", CURVE_SAMPLES),
]


def make_one(method_key: str, method: str, curve_key: str, curve: str) -> str:
    cfg = Config()           # 其余参数默认
    cfg.repeats = 50          # T = 50
    cfg.method = method
    cfg.compare_all = False
    cfg.curve_type = curve

    exp = run_experiment(cfg, (method,), cfg.seed)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    plot_error_curve(ax, exp)
    ax.set_title(f"Method: {method_key}   |   {exp.note}", fontsize=8)
    fig.tight_layout()

    path = os.path.join(FIG_DIR, f"{method_key}_{curve_key}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    # 简要日志
    m = exp.means[method]
    valid = exp.valid_counts[method]
    print(f"[{method_key}/{curve_key}] saved; "
          f"valid(min/max)={int(valid.min())}/{int(valid.max())} "
          f"mean_rmse(first/mid/last)={m[0]:.4g}/{m[len(m)//2]:.4g}/{m[-1]:.4g}")
    return path


def main() -> None:
    print("start", flush=True)
    for mk, mc in METHODS:
        for ck, cc in CURVES:
            make_one(mk, mc, ck, cc)
    print("ALL_FIGURES_DONE", flush=True)


if __name__ == "__main__":
    main()
