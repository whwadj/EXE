"""程序入口：初始化 PyTorch 默认配置并启动 Tkinter GUI。

默认使用 CPU 与 torch.float64，不强制要求 CUDA。
"""
from __future__ import annotations

import tkinter as tk

import torch


def main() -> None:
    # 默认使用 CPU 与 float64，保证数值精度及算法间公平比较
    torch.set_default_dtype(torch.float64)
    if hasattr(torch, "set_default_device"):
        torch.set_default_device("cpu")

    root = tk.Tk()

    # 延迟导入 GUI，避免在无显示环境下提前触发 Matplotlib 后端初始化
    from gui import LineFittingApp
    LineFittingApp(root)

    root.mainloop()


if __name__ == "__main__":
    main()

