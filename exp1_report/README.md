# 实验一 报告生成脚本（exp1_report）

本目录包含生成《实验一 直线拟合误差分析》Word 文档中全部图像与文档的脚本，供在 PyCharm 中复现或修改。

## 文件说明

| 文件 | 作用 |
|---|---|
| `make_figures.py` | 生成图 1～图 8：LSM / GD 的噪声、离群比例、偏离程度、样本数量与 RMSE 的关系图 |
| `make_gd_convergence.py` | 生成图 9：GD 拟合训练 MSE 随迭代次数的收敛曲线（默认 lr = 0.05） |
| `make_lr_figure.py` | 生成图 10(a)/10(b)：GD 训练 MSE 收敛曲线（不同 lr）与最终训练 MSE 随学习率 lr 的变化 |
| `make_compare_figures.py` | 生成图 11～图 14：LSM / GD / RANSAC 三种算法对比的误差曲线（噪声、离群比例、偏离程度、样本数量） |
| `build_docx.py` | 把 `figures/` 下的图像插入 Word 文档并标注题注，输出 `实验1.docx` |
| `figures/` | 生成的图像（PNG） |

## 运行环境

- 数据生成与绘图需要本项目解释器（Python 3.12 + torch + matplotlib），即 e1 Conda 环境：

```bash
D:\miniconda\envs\e1\python.exe make_figures.py
D:\miniconda\envs\e1\python.exe make_gd_convergence.py
D:\miniconda\envs\e1\python.exe make_lr_figure.py
D:\miniconda\envs\e1\python.exe make_compare_figures.py
```

- `build_docx.py` 需要 python-docx（e1 环境默认未装，可先安装）：

```bash
D:\miniconda\envs\e1\python.exe -m pip install python-docx
D:\miniconda\envs\e1\python.exe build_docx.py
```

## 路径说明

- 脚本会自动把上一级目录（E1 项目根目录）加入 `sys.path`，因此可直接 `import config / evaluation / fitting / visualization` 等模块。
- 生成的图像统一保存到本目录的 `figures/` 子目录。
- `build_docx.py` 默认把 `实验1.docx` 写入桌面；也可用命令行参数指定输出路径：

```bash
python build_docx.py "D:\输出路径\实验1.docx"
```

## 参数与可复现性

- 所有实验参数与文档一致：重复次数 T = 50，其余默认（k = 2、b = 1、N = 200、σ = 1、p = 20%、D = 15、seed = 42、include_outliers = True）。
- 相同参数与随机种子得到完全相同的结果，可完整复现。
