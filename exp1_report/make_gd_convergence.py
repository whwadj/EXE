"""生成 GD 拟合训练 MSE 随迭代次数的收敛曲线（默认 lr=0.05）。

使用本项目 fitting.gradient_descent_fit 的 loss_history，经 evaluation._gd_convergence_experiment
包装后，用 visualization.plot_error_curve 绘制（即项目自带的 GD 收敛曲线）。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import Config
from data_generator import generate_data, filter_data
from fitting import gradient_descent_fit
from evaluation import _gd_convergence_experiment
from visualization import plot_error_curve

BUILD = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BUILD, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main() -> None:
    cfg = Config()  # 默认参数，lr = 0.05
    data = generate_data(cfg, cfg.seed)
    xf, yf, _ = filter_data(data, cfg.include_outliers)

    r = gradient_descent_fit(xf, yf, cfg.lr, cfg.gd_max_iter, cfg.gd_tol)
    exp = _gd_convergence_experiment(r)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    plot_error_curve(ax, exp)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "gd_convergence.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print("SAVED", path)
    print("iters=", r.iterations, "first=", r.loss_history[0], "last=", r.loss_history[-1])


if __name__ == "__main__":
    main()
