"""GUI 控制模块：Tkinter 交互界面、事件响应、线程调度与图像刷新。

工作线程只负责数值计算（torch），不触碰 Tk 控件或 Matplotlib 画布；
结果通过 queue.Queue 传回，由主线程经 root.after() 轮询并绘图。
"""
from __future__ import annotations

import math
import os
import queue
import random
import threading
import traceback
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from config import (
    Config, ALL_METHODS, METHOD_LSM, METHOD_GD, METHOD_RANSAC,
    CURVE_NOISE, CURVE_RATIO, CURVE_DEVIATION, CURVE_SAMPLES, CURVE_GD,
)
from evaluation import compute_all, ComputeBundle
from visualization import plot_fitting_result, plot_error_curve

# 曲线类型：显示标签 -> 内部键
_CURVE_CHOICES = [
    ("噪声", CURVE_NOISE),
    ("离群比例", CURVE_RATIO),
    ("偏离程度", CURVE_DEVIATION),
    ("样本数量", CURVE_SAMPLES),
    ("GD收敛", CURVE_GD),
]
_CURVE_LABEL_TO_KEY = {label: key for label, key in _CURVE_CHOICES}

_TABLE_ORDER = (METHOD_LSM, METHOD_GD, METHOD_RANSAC)


class LineFittingApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("交互式直线拟合与误差分析系统")
        self.root.geometry("1260x860")
        self.root.minsize(1040, 720)
        try:
            self.root.option_add("*Font", ("Microsoft YaHei", 9))
        except Exception:
            pass

        self._busy = False
        self._suppress_trace = False
        self._bundle: ComputeBundle | None = None
        self._q: queue.Queue | None = None
        self._thread: threading.Thread | None = None

        self._build_variables()
        self._build_layout()
        self._wire_traces()

        # 启动后先执行一次默认更新
        self.root.after(80, self.update_plot)

    # ------------------------------------------------------------------ 变量
    def _build_variables(self) -> None:
        self.var_k = tk.StringVar(value="2.0")
        self.var_b = tk.StringVar(value="1.0")
        self.var_xmin = tk.StringVar(value="-10")
        self.var_xmax = tk.StringVar(value="10")
        self.var_n = tk.StringVar(value="200")
        self.var_sigma = tk.DoubleVar(value=1.0)
        self.var_ratio = tk.IntVar(value=20)          # 百分比 0..60
        self.var_dev = tk.DoubleVar(value=15.0)
        self.var_method = tk.StringVar(value=METHOD_LSM)
        self.var_include = tk.BooleanVar(value=True)
        self.var_compare = tk.BooleanVar(value=False)
        self.var_curve = tk.StringVar(value="噪声")
        self.var_seed = tk.StringVar(value="42")
        self.var_repeats = tk.StringVar(value="20")
        self.var_lr = tk.StringVar(value="0.05")
        self.var_gd_iter = tk.StringVar(value="2000")
        self.var_gd_tol = tk.StringVar(value="1e-8")
        self.var_rtrials = tk.StringVar(value="200")
        self.var_rthr = tk.StringVar(value="")        # 留空 = 自动 2.5*sigma
        self.status_var = tk.StringVar(value="就绪")

        # 滑块的实时数值标签
        self.lbl_sigma = tk.StringVar(value="σ = 1.0")
        self.lbl_ratio = tk.StringVar(value="p = 20%")
        self.lbl_dev = tk.StringVar(value="D = 15.0")

    def _all_vars(self):
        return [self.var_k, self.var_b, self.var_xmin, self.var_xmax, self.var_n,
                self.var_sigma, self.var_ratio, self.var_dev, self.var_method,
                self.var_include, self.var_compare, self.var_curve, self.var_seed,
                self.var_repeats, self.var_lr, self.var_gd_iter, self.var_gd_tol,
                self.var_rtrials, self.var_rthr]

    def _wire_traces(self) -> None:
        for var in self._all_vars():
            var.trace_add("write", self._mark_pending)

    def _mark_pending(self, *args) -> None:
        if not self._suppress_trace and not self._busy:
            self.status_var.set("参数尚未应用，请点击「更新拟合」")

    # ------------------------------------------------------------------ 布局
    def _build_layout(self) -> None:
        tk.Label(self.root, text="交互式直线拟合与误差分析系统",
                 font=("Microsoft YaHei", 15, "bold")).pack(pady=(6, 2))

        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True, padx=8)

        # 左侧参数面板
        left = ttk.Frame(main)
        left.pack(side="left", fill="y", padx=(0, 8))

        # 右侧绘图区
        right = ttk.Frame(main)
        right.pack(side="right", fill="both", expand=True)
        self._build_plots(right)

        # 底部：结果表 + 状态栏
        bottom = ttk.Frame(self.root)
        bottom.pack(fill="x", padx=8, pady=(2, 6))
        self._build_table(bottom)
        self._build_left(left)

    def _build_left(self, parent: ttk.Frame) -> None:
        # 理想直线参数
        lf1 = ttk.LabelFrame(parent, text="理想直线参数")
        lf1.pack(fill="x", pady=(0, 6))
        self._entry_row(lf1, 0, "斜率 k_true", self.var_k)
        self._entry_row(lf1, 1, "截距 b_true", self.var_b)
        self._entry_row(lf1, 2, "样本总数 N", self.var_n, spin=True)
        self._entry_row(lf1, 3, "x_min", self.var_xmin)
        self._entry_row(lf1, 4, "x_max", self.var_xmax)

        # 数据生成参数
        lf2 = ttk.LabelFrame(parent, text="数据生成参数")
        lf2.pack(fill="x", pady=(0, 6))
        ttk.Label(lf2, textvariable=self.lbl_sigma).grid(row=0, column=0, sticky="w", padx=6, pady=(4, 0))
        tk.Scale(lf2, from_=0.0, to=5.0, resolution=0.1, orient="horizontal",
                 variable=self.var_sigma, showvalue=False, length=230,
                 command=self._on_sigma).grid(row=1, column=0, sticky="we", padx=6)
        ttk.Label(lf2, textvariable=self.lbl_ratio).grid(row=2, column=0, sticky="w", padx=6, pady=(4, 0))
        tk.Scale(lf2, from_=0, to=60, resolution=1, orient="horizontal",
                 variable=self.var_ratio, showvalue=False, length=230,
                 command=self._on_ratio).grid(row=3, column=0, sticky="we", padx=6)
        ttk.Label(lf2, textvariable=self.lbl_dev).grid(row=4, column=0, sticky="w", padx=6, pady=(4, 0))
        tk.Scale(lf2, from_=0.0, to=25.0, resolution=0.5, orient="horizontal",
                 variable=self.var_dev, showvalue=False, length=230,
                 command=self._on_dev).grid(row=5, column=0, sticky="we", padx=6, pady=(0, 4))

        # 算法与实验设置
        lf3 = ttk.LabelFrame(parent, text="算法与实验设置")
        lf3.pack(fill="x", pady=(0, 6))
        ttk.Label(lf3, text="拟合方法").grid(row=0, column=0, sticky="w", padx=6, pady=3)
        cmb = ttk.Combobox(lf3, textvariable=self.var_method, state="readonly",
                           values=list(ALL_METHODS), width=10)
        cmb.grid(row=0, column=1, sticky="we", padx=6, pady=3)
        ttk.Label(lf3, text="曲线类型").grid(row=1, column=0, sticky="w", padx=6, pady=3)
        cmb2 = ttk.Combobox(lf3, textvariable=self.var_curve, state="readonly",
                            values=[c[0] for c in _CURVE_CHOICES], width=10)
        cmb2.grid(row=1, column=1, sticky="we", padx=6, pady=3)
        ttk.Checkbutton(lf3, text="包含离群点", variable=self.var_include).grid(
            row=2, column=0, columnspan=2, sticky="w", padx=6, pady=1)
        ttk.Checkbutton(lf3, text="显示全部算法对比", variable=self.var_compare).grid(
            row=3, column=0, columnspan=2, sticky="w", padx=6, pady=1)
        self._entry_row(lf3, 4, "随机种子 seed", self.var_seed)
        self._entry_row(lf3, 5, "重复次数 T", self.var_repeats)

        # 高级设置
        lf4 = ttk.LabelFrame(parent, text="高级设置（GD / RANSAC）")
        lf4.pack(fill="x", pady=(0, 6))
        self._entry_row(lf4, 0, "学习率 lr", self.var_lr)
        self._entry_row(lf4, 1, "最大迭代", self.var_gd_iter)
        self._entry_row(lf4, 2, "梯度容差 tol", self.var_gd_tol)
        self._entry_row(lf4, 3, "RANSAC 采样次数", self.var_rtrials)
        self._entry_row(lf4, 4, "RANSAC 阈值(空=自动)", self.var_rthr)

        # 按钮
        btns = ttk.Frame(parent)
        btns.pack(fill="x", pady=(0, 4))
        self.update_btn = ttk.Button(btns, text="更新拟合", command=self.update_plot)
        self.update_btn.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.new_data_btn = ttk.Button(btns, text="生成新数据", command=self.regenerate_data)
        self.new_data_btn.pack(side="left", fill="x", expand=True, padx=2)
        self.reset_btn = ttk.Button(btns, text="恢复默认参数", command=self.reset_parameters)
        self.reset_btn.pack(side="left", fill="x", expand=True, padx=(2, 0))

        # 保存当前图像（拟合结果图 + 误差曲线图）
        btns2 = ttk.Frame(parent)
        btns2.pack(fill="x", pady=(0, 4))
        self.save_btn = ttk.Button(btns2, text="保存图像", command=self.save_images)
        self.save_btn.pack(fill="x")

        ttk.Label(parent, textvariable=self.status_var, wraplength=250,
                  justify="left").pack(fill="x", pady=(2, 0))

    def _entry_row(self, parent: ttk.Frame, row: int, label: str, var: tk.Variable,
                   spin: bool = False) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        if spin:
            ttk.Spinbox(parent, textvariable=var, from_=2, to=100000, increment=10,
                        width=12).grid(row=row, column=1, sticky="we", padx=6, pady=3)
        else:
            ttk.Entry(parent, textvariable=var, width=12).grid(row=row, column=1,
                                                               sticky="we", padx=6, pady=3)

    def _build_plots(self, parent: ttk.Frame) -> None:
        self.fig = Figure(figsize=(7.5, 7.5), dpi=100, tight_layout=True)
        self.ax_fit = self.fig.add_subplot(211)
        self.ax_error = self.fig.add_subplot(212)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_table(self, parent: ttk.Frame) -> None:
        cols = ("method", "k", "b", "rmse", "mae", "train_mse", "n", "ms", "status")
        headings = {
            "method": "算法", "k": "斜率 k", "b": "截距 b", "rmse": "RMSE",
            "mae": "MAE", "train_mse": "训练MSE", "n": "有效样本", "ms": "耗时(ms)",
            "status": "状态",
        }
        widths = {"method": 150, "k": 80, "b": 80, "rmse": 90, "mae": 90,
                  "train_mse": 90, "n": 70, "ms": 90, "status": 260}
        self.table = ttk.Treeview(parent, columns=cols, show="headings", height=5)
        for c in cols:
            self.table.heading(c, text=headings[c])
            self.table.column(c, width=widths[c], anchor="center", stretch=(c == "status"))
        self.table.pack(fill="x")

    # ------------------------------------------------------------------ 滑块回调
    def _on_sigma(self, value) -> None:
        self.lbl_sigma.set(f"σ = {float(value):.1f}")

    def _on_ratio(self, value) -> None:
        self.lbl_ratio.set(f"p = {int(value)}%")

    def _on_dev(self, value) -> None:
        self.lbl_dev.set(f"D = {float(value):.1f}")

    # ------------------------------------------------------------------ 参数读取
    @staticmethod
    def _parse_float(var: tk.StringVar, name: str) -> float:
        text = var.get().strip()
        if not text:
            raise ValueError(f"{name} 不能为空")
        try:
            v = float(text)
        except ValueError:
            raise ValueError(f"{name} 不是有效数字: {text!r}")
        if not math.isfinite(v):
            raise ValueError(f"{name} 必须为有限数值")
        return v

    @staticmethod
    def _parse_int(var: tk.StringVar, name: str, lo: int | None = None,
                   hi: int | None = None) -> int:
        text = var.get().strip()
        if not text:
            raise ValueError(f"{name} 不能为空")
        try:
            v = int(float(text))
        except ValueError:
            raise ValueError(f"{name} 不是有效整数: {text!r}")
        if lo is not None and v < lo:
            raise ValueError(f"{name} 不能小于 {lo}")
        if hi is not None and v > hi:
            raise ValueError(f"{name} 不能大于 {hi}")
        return v

    def _read_config(self) -> Config | None:
        cfg = Config()
        try:
            cfg.k_true = self._parse_float(self.var_k, "斜率 k_true")
            cfg.b_true = self._parse_float(self.var_b, "截距 b_true")
            cfg.x_min = self._parse_float(self.var_xmin, "x_min")
            cfg.x_max = self._parse_float(self.var_xmax, "x_max")
            if cfg.x_max <= cfg.x_min:
                raise ValueError("x_max 必须大于 x_min")
            cfg.n_samples = self._parse_int(self.var_n, "样本总数 N", 2, 100000)

            cfg.sigma = float(self.var_sigma.get())
            cfg.outlier_ratio = float(self.var_ratio.get()) / 100.0
            cfg.deviation = float(self.var_dev.get())

            cfg.method = self.var_method.get()
            if cfg.method not in ALL_METHODS:
                raise ValueError(f"未知拟合方法: {cfg.method}")
            cfg.include_outliers = bool(self.var_include.get())
            cfg.compare_all = bool(self.var_compare.get())

            label = self.var_curve.get()
            if label not in _CURVE_LABEL_TO_KEY:
                raise ValueError(f"未知曲线类型: {label}")
            cfg.curve_type = _CURVE_LABEL_TO_KEY[label]

            cfg.seed = self._parse_int(self.var_seed, "随机种子 seed", 0)
            cfg.repeats = self._parse_int(self.var_repeats, "重复次数 T", 1, 50)

            cfg.lr = self._parse_float(self.var_lr, "学习率 lr")
            if cfg.lr <= 0:
                raise ValueError("学习率 lr 必须大于 0")
            cfg.gd_max_iter = self._parse_int(self.var_gd_iter, "最大迭代", 1, 1000000)
            cfg.gd_tol = self._parse_float(self.var_gd_tol, "梯度容差 tol")
            if cfg.gd_tol <= 0:
                raise ValueError("梯度容差 tol 必须大于 0")
            cfg.ransac_max_trials = self._parse_int(self.var_rtrials, "RANSAC 采样次数", 1, 1000000)

            thr_text = self.var_rthr.get().strip()
            if thr_text:
                cfg.ransac_threshold = self._parse_float(self.var_rthr, "RANSAC 阈值")
                if cfg.ransac_threshold <= 0:
                    raise ValueError("RANSAC 阈值必须大于 0")
            else:
                cfg.ransac_threshold = None
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            self.status_var.set("参数错误，已保留上次结果")
            return None
        return cfg

    # ------------------------------------------------------------------ 事件
    def update_plot(self) -> None:
        if self._busy:
            return
        cfg = self._read_config()
        if cfg is None:
            return
        self._start_compute(cfg)

    def regenerate_data(self) -> None:
        if self._busy:
            return
        # 更换随机种子（保留其余参数），重新生成数据并刷新
        new_seed = random.randint(0, 10 ** 9)
        self._suppress_trace = True
        try:
            self.var_seed.set(str(new_seed))
        finally:
            self._suppress_trace = False
        self.update_plot()

    def reset_parameters(self) -> None:
        if self._busy:
            return
        self._suppress_trace = True
        try:
            self.var_k.set("2.0")
            self.var_b.set("1.0")
            self.var_xmin.set("-10")
            self.var_xmax.set("10")
            self.var_n.set("200")
            self.var_sigma.set(1.0)
            self.var_ratio.set(20)
            self.var_dev.set(15.0)
            self.var_method.set(METHOD_LSM)
            self.var_include.set(True)
            self.var_compare.set(False)
            self.var_curve.set("噪声")
            self.var_seed.set("42")
            self.var_repeats.set("20")
            self.var_lr.set("0.05")
            self.var_gd_iter.set("2000")
            self.var_gd_tol.set("1e-8")
            self.var_rtrials.set("200")
            self.var_rthr.set("")
            self._on_sigma("1.0")
            self._on_ratio("20")
            self._on_dev("15.0")
        finally:
            self._suppress_trace = False
        self.update_plot()

    def save_images(self) -> None:
        """保存当前生成的拟合结果图与误差曲线图为 PNG（用户选择文件夹）。"""
        if self._busy:
            return
        if self._bundle is None:
            messagebox.showinfo("提示", "请先点击「更新拟合」生成图像后再保存。")
            return

        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        initial = desktop if os.path.isdir(desktop) else os.path.expanduser("~")
        folder = filedialog.askdirectory(title="选择保存图像的文件夹", initialdir=initial)
        if not folder:
            return

        try:
            fig_fit = Figure(figsize=(7.0, 4.5))
            FigureCanvasAgg(fig_fit)
            ax_fit = fig_fit.add_subplot(111)
            plot_fitting_result(ax_fit, self._bundle)
            fig_fit.tight_layout()
            p_fit = os.path.join(folder, "拟合结果图.png")
            fig_fit.savefig(p_fit, dpi=200)

            fig_err = Figure(figsize=(7.0, 4.5))
            FigureCanvasAgg(fig_err)
            ax_err = fig_err.add_subplot(111)
            plot_error_curve(ax_err, self._bundle.experiment)
            fig_err.tight_layout()
            p_err = os.path.join(folder, "误差曲线图.png")
            fig_err.savefig(p_err, dpi=200)
        except Exception as exc:
            messagebox.showerror("保存失败", f"保存图像时出错：{exc}")
            self.status_var.set("保存失败")
            return

        self.status_var.set(f"图像已保存到 {folder}")
        messagebox.showinfo("保存成功", f"已保存：\n{p_fit}\n{p_err}")

    # ------------------------------------------------------------------ 线程
    def _start_compute(self, cfg: Config) -> None:
        self._busy = True
        self.update_btn.config(state="disabled")
        self.new_data_btn.config(state="disabled")
        self.reset_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.status_var.set("计算中…")

        self._q = queue.Queue()

        def worker() -> None:
            try:
                bundle = compute_all(cfg)
                self._q.put(("ok", bundle))
            except Exception:
                self._q.put(("err", traceback.format_exc()))

        self._thread = threading.Thread(target=worker, daemon=True)
        self._thread.start()
        self.root.after(60, self._poll)

    def _poll(self) -> None:
        if self._q is None:
            return
        try:
            kind, payload = self._q.get_nowait()
        except queue.Empty:
            if self._thread is not None and self._thread.is_alive():
                self.root.after(60, self._poll)
            return

        self._busy = False
        self.update_btn.config(state="normal")
        self.new_data_btn.config(state="normal")
        self.reset_btn.config(state="normal")
        self.save_btn.config(state="normal")

        if kind == "ok":
            self._bundle = payload
            self._draw(payload)
            self.status_var.set("更新完成")
        else:
            self.status_var.set("计算失败")
            messagebox.showerror("计算失败", payload)

    # ------------------------------------------------------------------ 绘制
    def _draw(self, bundle: ComputeBundle) -> None:
        plot_fitting_result(self.ax_fit, bundle)
        plot_error_curve(self.ax_error, bundle.experiment)
        self._update_table(bundle)
        self.canvas.draw_idle()

    def _update_table(self, bundle: ComputeBundle) -> None:
        for row in self.table.get_children():
            self.table.delete(row)

        def fmt(v, nd=6):
            return f"{v:.{nd}g}"

        for m in _TABLE_ORDER:
            res = bundle.results.get(m)
            if res is None:
                continue
            met = bundle.metrics.get(m)
            if res.success and met is not None:
                vals = (m, fmt(res.k), fmt(res.b), fmt(met.rmse), fmt(met.mae),
                        fmt(met.train_mse), str(met.n_used), f"{res.elapsed_ms:.3f}",
                        res.message)
            else:
                vals = (m, "—", "—", "—", "—", "—", "—", f"{res.elapsed_ms:.3f}", res.message)
            self.table.insert("", "end", values=vals)

        if bundle.reference is not None and bundle.reference.success:
            self.table.insert("", "end", values=(
                "LSM(无离群点)", fmt(bundle.reference.k), fmt(bundle.reference.b),
                "—", "—", "—", "—", f"{bundle.reference.elapsed_ms:.3f}",
                "参考线（不含人工离群点）"))
