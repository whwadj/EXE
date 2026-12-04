"""生成“全部算法对比”的 4 张误差曲线图（LSM + GD + RANSAC 同时显示，T=50，默认参数）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    Config, ALL_METHODS,
    CURVE_NOISE, CURVE_RATIO, CURVE_DEVIATION, CURVE_SAMPLES,
)
from evaluation import run_experiment
from visualization import plot_error_curve

BUILD = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BUILD, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CURVES = [
    ("all_noise", CURVE_NOISE),
    ("all_ratio", CURVE_RATIO),
    ("all_deviation", CURVE_DEVIATION),
    ("all_samples", CURVE_SAMPLES),
]


def main() -> None:
    methods = tuple(ALL_METHODS)
    for key, curve in CURVES:
        cfg = Config()          # 其余参数默认
        cfg.repeats = 50        # T = 50
        cfg.compare_all = True
        cfg.curve_type = curve

        exp = run_experiment(cfg, methods, cfg.seed)

        fig, ax = plt.subplots(figsize=(8.0, 4.6))
        plot_error_curve(ax, exp)
        fig.tight_layout()
        path = os.path.join(FIG_DIR, f"{key}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)

        info = []
        for m in methods:
            v = exp.valid_counts[m]
            info.append(f"{m} valid(min/max)={int(v.min())}/{int(v.max())}")
        print(f"SAVED {key}: " + "; ".join(info), flush=True)


if __name__ == "__main__":
    main()
