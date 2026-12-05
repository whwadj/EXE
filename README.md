# 交互式二维直线拟合与抗噪声性能分析系统

基于 PyTorch + Tkinter + Matplotlib 的课程实验项目。自主实现最小二乘法（LSM）、
梯度下降法（GD）与随机采样一致性算法（RANSAC），完成含高斯噪声与离群点的二维
直线拟合，并提供控制变量误差曲线与重复实验统计。

## 环境要求

- **Miniconda**（独立环境）
- **Python 3.12**（项目解释器必须为 3.12）
- PyTorch（CPU 版即可）、NumPy（辅助）、Matplotlib、Tkinter

## 安装（Miniconda / Python 3.12）

```bash
conda create -n line-fitting python=3.12 pip tk
conda activate line-fitting

# CPU 版 PyTorch（以官方安装说明为准；本项目不要求 CUDA）
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install matplotlib numpy
```

也可使用 `environment.yml`：

```bash
conda env create -f environment.yml
conda activate line-fitting
```

核对环境：

```bash
python --version
python -c "import torch, matplotlib, tkinter; print(torch.__version__)"
```

> 在 PyCharm 中，将本项目（`E1` 文件夹）作为项目根目录打开，
> 并把 Project Interpreter 设置为 `line-fitting` Conda 环境中的 Python 3.12。

## 运行

```bash
python main.py
```

## 项目结构

```text
E1/
├── main.py             # 程序入口
├── config.py           # 默认配置与数据结构（Config/DataSet/FitResult/Metrics）
├── data_generator.py   # 数据生成与筛选（基础随机量复用，保证公平）
├── fitting.py          # 三种拟合算法（LSM / GD / RANSAC）
├── evaluation.py       # 误差指标与批量实验（控制变量 + 重复实验）
├── visualization.py    # 图像绘制（拟合图 + 误差曲线）
├── gui.py              # Tkinter GUI 与事件控制（工作线程 + 主线程绘图）
├── requirements.txt
├── environment.yml
└── README.md
```

## 功能说明

- **六项数据控制**：理想斜率 k、理想截距 b、样本总数 N、高斯噪声强度 σ、
  离群点比例 p、离群点偏离程度 D，均可自主调节。
- **三种算法**：LSM（解析解）、GD（PyTorch autograd + 手动更新/清零/收敛判断）、
  RANSAC（随机采样 + 内点统计 + LSM 重拟合），均自主实现，不调用封装回归模型。
- **包含 / 排除离群点**切换、**多算法对比**、**曲线类型**（噪声 / 离群比例 /
  偏离程度 / 样本数量 / GD 收敛）自由切换。
- **随机可复现**：通过 `torch.Generator` 管理随机流；相同 (seed, N) 复用基础随机量，
  数据生成、RANSAC 采样、批量实验使用相互独立且可复现的随机数流。
- **公平比较**：同一重复实验内三种算法共享相同观测数据；控制变量扫描复用
  相同基础随机量。
- **误差区分**：训练 MSE（拟合线与含噪观测数据）与真实直线 RMSE（拟合线与无噪声
  真实模型）分别计算、分别展示，不混用。
- 默认使用 **CPU + torch.float64**。


## 说明

文档中的参数范围、阈值、学习率、重复次数均为建议配置，均可在“高级设置”中调整。
