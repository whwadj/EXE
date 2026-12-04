"""生成 GD 收敛（训练 MSE）与学习率 lr 的关系：两张独立图（上下排布）。

(a) 训练 MSE 随迭代次数的收敛曲线（不同 lr）
(b) 最终训练 MSE 随 lr 的变化（临近 lr=1 加密取点，展示发散）

数据来源：本项目 fitting.gradient_descent_fit 的 loss_history；T=50 次重复平均。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from config import Config
from data_generator import generate_data, filter_data
from fitting import gradient_descent_fit

BUILD = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BUILD, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 全部采样点（临近 lr=1 处加密）
UNION_LR = [0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8,
            0.9, 0.95, 0.98, 0.99, 1.0, 1.01, 1.02, 1.05, 1.1, 1.2]
# 图(a)：仅取收敛/临界部分（lr<=1.0），避免发散曲线使纵轴失真
LR_A = [0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0]

T = 50
MAX_ITER = 2000
TOL = 1e-8


def main() -> None:
    cfg = Config()
    histories = {lr: [] for lr in UNION_LR}
    finals = {lr: [] for lr in UNION_LR}
    fail = {lr: 0 for lr in UNION_LR}

    for t in range(T):
        rep_seed = cfg.seed + 10000 + t
        data = generate_data(cfg, rep_seed)
        xf, yf, _ = filter_data(data, cfg.include_outliers)
        for lr in UNION_LR:
            r = gradient_descent_fit(xf, yf, lr, MAX_ITER, TOL)
            h = np.asarray(r.loss_history, dtype=float)
            histories[lr].append(h)
            finals[lr].append(float(h[-1]))
            if not r.success:
                fail[lr] += 1
        if (t + 1) % 10 == 0:
            print(f"repeat {t + 1}/{T} done", flush=True)

    mean_curves = {}
    final_mean = {}
    for lr in UNION_LR:
        maxlen = max(len(h) for h in histories[lr])
        arr = np.full((T, maxlen), np.nan)
        for i, h in enumerate(histories[lr]):
            arr[i, :len(h)] = h
            arr[i, len(h):] = h[-1]          # 收敛后以末值填充
        mean_curves[lr] = np.nanmean(arr, axis=0)
        final_mean[lr] = float(np.mean(finals[lr]))

    # ---------------- 图 (a)：收敛曲线 ----------------
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    converging = [lr for lr in LR_A if lr < 1.0]
    cmap = plt.cm.viridis(np.linspace(0.1, 0.85, len(converging)))
    for c, lr in zip(cmap, converging):
        y = mean_curves[lr]
        x = np.arange(len(y))
        ax.plot(x, y, color=c, linewidth=1.4, label=f"lr={lr:g}")
    y = mean_curves[1.0]
    x = np.arange(len(y))
    ax.plot(x, y, color="black", linewidth=2.2, label="lr=1.0 (not converge)")
    ax.set_xlim(0, 400)
    ax.set_ylim(95, 265)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Training MSE")
    ax.set_title("(a) GD convergence (training MSE vs iteration, mean of T = 50)", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.5, ncol=3, loc="upper right")
    fig.tight_layout()
    p_a = os.path.join(FIG_DIR, "lr_convergence_a.png")
    fig.savefig(p_a, dpi=150)
    plt.close(fig)

    # ---------------- 图 (b)：最终 MSE vs lr ----------------
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for lr in UNION_LR:
        v = float(np.log10(final_mean[lr]))  # 用 log10(final MSE) 作纵轴，避免 1e305 溢出
        if lr < 1.0:
            ax.plot(lr, v, "o", color="#1f77b4", markersize=5, zorder=3)
        elif lr == 1.0:
            ax.plot(lr, v, "s", color="#ff7f0e", markersize=6, zorder=3)
        elif fail[lr] > 0:
            ax.plot(lr, v, "x", color="red", markersize=8, markeredgewidth=1.6, zorder=3)
        else:
            ax.plot(lr, v, "^", color="red", markersize=6, zorder=3)

    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate lr")
    ax.set_ylabel("log10(final training MSE)")
    ax.set_title("(b) Final training MSE vs lr (mean of T = 50)", fontsize=10)
    ax.grid(True, alpha=0.3, which="both")
    handles = [
        Line2D([], [], marker="o", ls="none", color="#1f77b4", label="converged (lr < 1)"),
        Line2D([], [], marker="s", ls="none", color="#ff7f0e", label="lr = 1.0 (not converge)"),
        Line2D([], [], marker="^", ls="none", color="red", label="diverging (lr > 1)"),
        Line2D([], [], marker="x", ls="none", color="red", label="overflow (fit failed)"),
        Line2D([], [], color="gray", linestyle="--", label="critical lr = 1.0"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper left")
    fig.tight_layout()
    p_b = os.path.join(FIG_DIR, "lr_convergence_b.png")
    fig.savefig(p_b, dpi=150)
    plt.close(fig)

    print("SAVED", p_a, flush=True)
    print("SAVED", p_b, flush=True)
    for lr in UNION_LR:
        print(f"lr={lr:<6} fail={fail[lr]:<3} final_mean={final_mean[lr]:.4g}", flush=True)


if __name__ == "__main__":
    main()
