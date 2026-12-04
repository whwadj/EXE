"""非 GUI 冒烟测试：验证核心算法与数据生成的正确性。

运行方式（在已安装 torch / numpy 的 Python 3.12 环境中，于项目根目录执行）：
    python smoke_test.py
"""
from __future__ import annotations

import torch

from config import Config
from data_generator import generate_data, filter_data, clear_draws_cache
from fitting import least_squares_fit, gradient_descent_fit, fit_line
from evaluation import calculate_metrics, run_experiment, compute_all

torch.set_default_dtype(torch.float64)

_failures: list[str] = []


def check(name: str, cond: bool) -> None:
    ok = bool(cond)
    print(("PASS" if ok else "FAIL"), "-", name)
    if not ok:
        _failures.append(name)


def main() -> None:
    # 1. 数据可复现
    c = Config(n_samples=100, seed=42)
    d1 = generate_data(c, 42)
    d2 = generate_data(c, 42)
    check("数据可复现 (相同 seed -> 相同 y_obs)", torch.equal(d1.y_obs, d2.y_obs))

    # 2. N=100、p=30% -> 离群标记 30、总点 100
    c = Config(n_samples=100, outlier_ratio=0.30, seed=7)
    d = generate_data(c, 7)
    check("离群点数量 = 30", d.n_outliers == 30)
    check("总点数 = 100", d.n == 100)

    # 3. sigma=0、p=0 -> 三种方法恢复真实直线
    c = Config(k_true=2.0, b_true=1.0, n_samples=100, sigma=0.0, outlier_ratio=0.0, seed=0)
    d = generate_data(c, 0)
    xf, yf, _ = filter_data(d, True)
    for m in ("LSM", "GD", "RANSAC"):
        r = fit_line(m, xf, yf, c, 0)
        met = calculate_metrics(r.k, r.b, xf, yf, c)
        check(f"{m} 恢复真实直线 (sigma=0,p=0) RMSE<1e-5",
              r.success and met.rmse < 1e-5)

    # 4. 负斜率
    c = Config(k_true=-1.5, b_true=4.0, n_samples=80, sigma=0.0, outlier_ratio=0.0, seed=1)
    d = generate_data(c, 1)
    xf, yf, _ = filter_data(d, True)
    r = least_squares_fit(xf, yf)
    check("负斜率 LSM k≈-1.5, b≈4",
          r.success and abs(r.k + 1.5) < 1e-8 and abs(r.b - 4.0) < 1e-8)

    # 5. 水平直线
    c = Config(k_true=0.0, b_true=3.0, n_samples=80, sigma=0.0, outlier_ratio=0.0, seed=2)
    d = generate_data(c, 2)
    xf, yf, _ = filter_data(d, True)
    r = least_squares_fit(xf, yf)
    check("水平直线 LSM k≈0, b≈3", r.success and abs(r.k) < 1e-8 and abs(r.b - 3.0) < 1e-8)

    # 6. GD 充分收敛后与 LSM 一致
    c = Config(k_true=2.0, b_true=1.0, n_samples=200, sigma=1.0, outlier_ratio=0.0, seed=3)
    d = generate_data(c, 3)
    xf, yf, _ = filter_data(d, True)
    r_l = least_squares_fit(xf, yf)
    r_g = gradient_descent_fit(xf, yf, c.lr, c.gd_max_iter, c.gd_tol)
    check("GD 成功收敛", r_g.success and r_g.iterations < c.gd_max_iter)
    check("GD vs LSM 参数一致 (|Δk|<1e-5)",
          r_l.success and r_g.success and abs(r_l.k - r_g.k) < 1e-5 and abs(r_l.b - r_g.b) < 1e-5)

    # 7. RANSAC 抗离群点
    c = Config(k_true=2.0, b_true=1.0, n_samples=200, sigma=0.3,
               outlier_ratio=0.30, deviation=20.0, seed=4)
    d = generate_data(c, 4)
    xf, yf, _ = filter_data(d, True)
    r_r = fit_line("RANSAC", xf, yf, c, 4)
    met_r = calculate_metrics(r_r.k, r_r.b, xf, yf, c) if r_r.success else None
    check("RANSAC 抗离群点且接近真实",
          r_r.success and met_r is not None and met_r.rmse < 1.0 and abs(r_r.k - 2.0) < 0.2)

    # 8. LSM 被离群点带偏（真实误差显著大于 RANSAC）
    r_l = least_squares_fit(xf, yf)
    met_l = calculate_metrics(r_l.k, r_l.b, xf, yf, c)
    check("LSM 有离群点时误差 > RANSAC",
          met_r is not None and met_l.rmse > met_r.rmse)

    # 9. run_experiment 返回正确长度
    c = Config(seed=5, repeats=3, curve_type="noise", compare_all=False)
    exp = run_experiment(c, ("LSM",), 5)
    check("噪声实验返回 21 个扫描值", exp.x_values.shape[0] == 21)

    # 10. 包含/排除离群点的样本数
    c = Config(n_samples=100, outlier_ratio=0.20, seed=6)
    d = generate_data(c, 6)
    xf_in, _, _ = filter_data(d, True)
    xf_out, _, _ = filter_data(d, False)
    check("包含/排除离群点样本数正确", xf_in.numel() == 100 and xf_out.numel() == 80)

    # 11. compute_all 端到端（全部算法 + 噪声实验 + 参考线）
    c = Config(seed=11, compare_all=True, curve_type="noise", repeats=2,
               include_outliers=True, outlier_ratio=0.20)
    bundle = compute_all(c)
    check("compute_all 全算法噪声实验",
          set(bundle.results) == {"LSM", "GD", "RANSAC"}
          and bundle.experiment is not None
          and bundle.experiment.x_values.shape[0] == 21)
    check("compute_all 生成无离群点参考线",
          bundle.reference is not None and bundle.reference.success)

    # 12. compute_all GD 收敛曲线
    c = Config(seed=12, curve_type="gd_convergence", method="LSM")
    bundle = compute_all(c)
    check("compute_all GD 收敛曲线",
          bundle.experiment is not None and "GD" in bundle.results
          and len(bundle.experiment.x_values) > 0)

    # 13. 复用基础随机量：改变 sigma 不改变基础噪声方向（仅缩放）
    clear_draws_cache()
    c1 = Config(sigma=1.0, seed=13)
    c2 = Config(sigma=2.0, seed=13)
    d1 = generate_data(c1, 13)
    d2 = generate_data(c2, 13)
    check("改变 sigma 复用相同基础随机量（缩放关系）",
          torch.allclose(d2.y_noisy - d2.y_true, 2.0 * (d1.y_noisy - d1.y_true)))

    print()
    if _failures:
        print(f"{len(_failures)} 项失败: {_failures}")
        raise SystemExit(1)
    print("全部通过 (ALL TESTS PASSED)")


if __name__ == "__main__":
    main()
