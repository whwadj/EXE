"""图像绘制模块：散点图、拟合直线与误差曲线。

仅使用 matplotlib 的 Figure / Axes 接口，由 GUI 传入已创建的 Axes。
图表标签使用英文，避免中文字体兼容问题。
"""
from __future__ import annotations

import numpy as np

from config import METHOD_STYLE, METHOD_RANSAC, CURVE_RATIO, CURVE_GD, METHOD_GD


def plot_fitting_result(ax, bundle) -> None:
    """绘制拟合结果图：散点、真实直线、各算法拟合直线及可选参考线。"""
    ax.clear()
    dataset = bundle.dataset
    config = bundle.config

    x_np = dataset.x.detach().cpu().numpy()
    y_obs_np = dataset.y_obs.detach().cpu().numpy()
    normal_mask = (~dataset.outlier_mask).detach().cpu().numpy()
    outlier_mask = dataset.outlier_mask.detach().cpu().numpy()

    ax.scatter(x_np[normal_mask], y_obs_np[normal_mask], s=16, c="#1f77b4",
               alpha=0.85, label="Normal points", zorder=3)
    if np.any(outlier_mask):
        ax.scatter(x_np[outlier_mask], y_obs_np[outlier_mask], s=30, c="#ff7f0e",
                   marker="x", linewidths=1.3, label="Outliers (labeled)", zorder=4)

    xs = np.array([config.x_min, config.x_max], dtype=float)
    ax.plot(xs, config.k_true * xs + config.b_true, color="#333333",
            linestyle="-.", linewidth=1.6, label="True line", zorder=2)

    for m, res in bundle.results.items():
        if res.success:
            style = METHOD_STYLE[m]
            ax.plot(xs, res.k * xs + res.b, color=style["color"],
                    linestyle=style["linestyle"], linewidth=2.0,
                    label=style["label"], zorder=5)

    # RANSAC 识别出的外点（空心圆），仅在存在内点掩码时展示
    ransac_res = bundle.results.get(METHOD_RANSAC)
    if ransac_res is not None and ransac_res.success and ransac_res.inlier_mask is not None:
        inlier_mask = ransac_res.inlier_mask.detach().cpu()
        if bundle.fit_indices.numel() == inlier_mask.numel():
            detected_out_idx = bundle.fit_indices[~inlier_mask].detach().cpu().numpy()
            if detected_out_idx.size > 0:
                ax.scatter(x_np[detected_out_idx], y_obs_np[detected_out_idx], s=64,
                           facecolors="none", edgecolors="#2ca02c", linewidths=1.0,
                           label="RANSAC outliers", zorder=6)

    # 无离群点 LSM 参考线（与“理想真实直线”不是同一概念）
    if bundle.reference is not None and bundle.reference.success:
        ax.plot(xs, bundle.reference.k * xs + bundle.reference.b, color="#ff7f0e",
                linestyle="-", linewidth=1.4, label="LSM (no outliers, ref)", zorder=5)

    include_txt = "included" if config.include_outliers else "excluded"
    title = (f"Line fitting  |  N={dataset.n}, k={config.k_true:g}, b={config.b_true:g}, "
             f"sigma={config.sigma:g}, p={config.outlier_ratio:.0%}, D={config.deviation:g}, "
             f"outliers {include_txt}")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(config.x_min, config.x_max)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")


def plot_error_curve(ax, experiment) -> None:
    """绘制误差曲线：平均 RMSE（含 ±1 标准差阴影）或 GD 收敛训练 MSE。"""
    ax.clear()
    exp = experiment
    if exp is None:
        ax.set_title("No experiment", fontsize=9)
        return

    if exp.curve_type == CURVE_GD:
        ys = np.asarray(exp.means.get(METHOD_GD, []), dtype=float)
        xs = np.asarray(exp.x_values, dtype=float)
        style = METHOD_STYLE[METHOD_GD]
        ax.plot(xs, ys, color=style["color"], linewidth=2.0, label="GD training MSE")
        if ys.size and np.all(np.isfinite(ys)) and float(np.min(ys)) > 0:
            ax.set_yscale("log")
        ax.set_ylabel("Training MSE")
        ax.set_xlabel(exp.x_label)
        ax.set_title(exp.note, fontsize=9)
    else:
        xv = np.asarray(exp.x_values, dtype=float)
        display_x = xv * 100.0 if exp.curve_type == CURVE_RATIO else xv
        current_v = (exp.current_value * 100.0 if exp.current_value is not None
                     and exp.curve_type == CURVE_RATIO else exp.current_value)

        for m in exp.methods:
            style = METHOD_STYLE[m]
            mean = np.asarray(exp.means.get(m, []), dtype=float)
            std = np.asarray(exp.stds.get(m, []), dtype=float)
            ax.plot(display_x, mean, color=style["color"], linestyle=style["linestyle"],
                    linewidth=2.0, label=style["label"])
            if std.size == mean.size and np.any(np.isfinite(std)):
                lower = np.maximum(mean - std, 0.0)
                upper = mean + std
                ax.fill_between(display_x, lower, upper, color=style["color"], alpha=0.15)

        if current_v is not None:
            ax.axvline(current_v, color="#999999", linestyle="--", linewidth=1.0, alpha=0.8)

        ax.set_ylabel("RMSE (vs. true line)")
        ax.set_xlabel(exp.x_label + (" (%)" if exp.curve_type == CURVE_RATIO else ""))
        ax.set_title(exp.note, fontsize=9)

    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
