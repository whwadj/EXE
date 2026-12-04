"""用 python-docx 构建实验一 Word 文档：标题 + 参数说明 + 8 张图与题注。"""
import os
import sys

from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

BUILD = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BUILD, "figures")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.expanduser("~"), "Desktop", "实验1.docx")


def set_run_font(run, latin="Times New Roman", east="宋体", size=None,
                 bold=None, italic=None, color=None):
    run.font.name = latin
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east)


def add_body(doc, text, size=10.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    set_run_font(r, size=size)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    set_run_font(r, size=9, italic=True)
    return p


def add_figure(doc, img_path, caption, width_cm=14.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    run.add_picture(img_path, width=Cm(width_cm))
    add_caption(doc, caption)


def add_heading_cn(doc, text, level, size):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        set_run_font(r, east="黑体", size=size, bold=True, color=RGBColor(0, 0, 0))
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return h


def configure_page_and_style(doc):
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    for attr in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, attr, Cm(2.54))

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "宋体")


SECTIONS = [
    ("一、LSM 拟合误差与各参数的关系", [
        ("LSM_noise.png", "图 1  LSM 拟合真实直线 RMSE 随高斯噪声强度 σ 的变化（T = 50，其余参数默认）"),
        ("LSM_ratio.png", "图 2  LSM 拟合真实直线 RMSE 随离群点比例 p 的变化（T = 50，其余参数默认）"),
        ("LSM_deviation.png", "图 3  LSM 拟合真实直线 RMSE 随离群点偏离程度 D 的变化（T = 50，其余参数默认）"),
        ("LSM_samples.png", "图 4  LSM 拟合真实直线 RMSE 随样本总数 N 的变化（T = 50，其余参数默认）"),
    ]),
    ("二、GD 拟合误差与各参数的关系", [
        ("GD_noise.png", "图 5  GD 拟合真实直线 RMSE 随高斯噪声强度 σ 的变化（T = 50，其余参数默认）"),
        ("GD_ratio.png", "图 6  GD 拟合真实直线 RMSE 随离群点比例 p 的变化（T = 50，其余参数默认）"),
        ("GD_deviation.png", "图 7  GD 拟合真实直线 RMSE 随离群点偏离程度 D 的变化（T = 50，其余参数默认）"),
        ("GD_samples.png", "图 8  GD 拟合真实直线 RMSE 随样本总数 N 的变化（T = 50，其余参数默认）"),
        ("gd_convergence.png", "图 9  GD 拟合训练 MSE 随迭代次数的收敛曲线（默认学习率 lr = 0.05，seed = 42）"),
    ]),
]

INTRO = [
    "本组图由本项目程序中的控制变量误差曲线实验直接生成：由 evaluation.run_experiment 扫描"
    "某一参数并计算 T 次重复实验的误差，再由 visualization.plot_error_curve 绘制曲线。重复实验"
    "次数取 T = 50，其余参数均为系统默认值：理想斜率 k = 2.0、截距 b = 1.0、样本总数 N = 200、"
    "高斯噪声强度 σ = 1.0、离群点比例 p = 20%、离群点偏离程度 D = 15、包含离群点"
    "（include_outliers = True）、随机种子 seed = 42。",
    "各图纵坐标为拟合直线相对无噪声真实直线的均方根误差 RMSE；实线为 T 次重复实验的 RMSE 均值，"
    "阴影为均值 ±1 个标准差（表示重复实验的波动范围，而非置信区间）；灰色竖直虚线标出当前参数取值。"
    "每张子图仅改变横轴对应参数，其余参数固定，符合控制变量法。",
    "需要说明的是，梯度下降法采用均方误差目标，与最小二乘法本质上求解同一优化问题；在本实验参数下"
    "GD 均能充分收敛，因此第二组（GD）曲线与第一组（LSM）几乎重合，这与理论预期一致。",
]


def main():
    missing = [fn for _, items in SECTIONS for fn, _ in items
               if not os.path.exists(os.path.join(FIG_DIR, fn))]
    for _fn in ("gd_convergence.png", "lr_convergence_a.png", "lr_convergence_b.png",
                "all_noise.png", "all_ratio.png", "all_deviation.png", "all_samples.png"):
        if not os.path.exists(os.path.join(FIG_DIR, _fn)):
            missing.append(_fn)
    if missing:
        print("MISSING_FIGURES:", missing)
        raise SystemExit(1)

    doc = Document()
    configure_page_and_style(doc)

    title = doc.add_heading("实验一  直线拟合误差分析", level=0)
    for r in title.runs:
        set_run_font(r, east="黑体", size=18, bold=True, color=RGBColor(0, 0, 0))
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for para in INTRO:
        add_body(doc, para)

    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(4)
    note.paragraph_format.space_after = Pt(8)
    r = note.add_run("注：文中各图均由本项目程序生成（图 1～图 9 使用 visualization.plot_error_curve，"
                     "图 10(a)(b) 基于 fitting.gradient_descent_fit 的 loss_history 绘制）；"
                     "使用相同参数与随机种子可完整复现。")
    set_run_font(r, size=9, italic=True)

    for heading, items in SECTIONS:
        add_heading_cn(doc, heading, level=1, size=14)
        for fn, caption in items:
            add_figure(doc, os.path.join(FIG_DIR, fn), caption)

    # 第三节：GD 收敛（训练 MSE）与学习率 lr 的关系
    add_heading_cn(doc, "三、GD 收敛（训练 MSE）与学习率 lr 的关系", level=1, size=14)
    add_body(
        doc,
        "为考察学习率 lr 对梯度下降收敛过程的影响，在相同数据参数与 T = 50 次重复实验下，"
        "取多组学习率运行梯度下降（lr = 0.005～1.2，并在临近发散的 lr = 1 附近加密取点），"
        "记录每次迭代的训练 MSE（即拟合结果中的 loss_history），并对 50 次重复取平均。",
    )
    add_figure(
        doc,
        os.path.join(FIG_DIR, "lr_convergence_a.png"),
        "图 10(a)  GD 训练 MSE 随迭代次数的收敛曲线（不同学习率 lr，T = 50 次重复平均）",
    )
    add_figure(
        doc,
        os.path.join(FIG_DIR, "lr_convergence_b.png"),
        "图 10(b)  GD 最终训练 MSE 随学习率 lr 的变化（临近 lr = 1 处加密取点，T = 50 次重复平均）",
    )
    add_body(
        doc,
        "由图 10(a) 可见：lr 过小收敛缓慢；lr 接近 0.5 时最快；lr 继续增大并趋近 1 时收敛明显变慢；"
        "lr = 1.0 时不再收敛。由图 10(b) 可见：lr < 1 时最终训练 MSE 均收敛到同一水平（约 105.4）；"
        "lr = 1.0 时停在初始水平附近；lr > 1 时训练 MSE 迅速发散并最终溢出。由此得到临近发散的"
        "大致范围：稳定收敛区间为 0 < lr < 1，发散临界约为 lr = 1，即 lr > 1 时开始发散，"
        "lr ≳ 1.1 时 2000 次迭代内损失溢出、拟合失败。",
    )

    # 第四节：三种算法对比（仅追加图表与题注，不改动已有文本）
    add_heading_cn(doc, "四、三种算法对比（LSM / GD / RANSAC）", level=1, size=14)
    add_figure(
        doc,
        os.path.join(FIG_DIR, "all_noise.png"),
        "图 11  LSM / GD / RANSAC 三种算法拟合 RMSE 随高斯噪声强度 σ 的变化（T = 50）",
    )
    add_figure(
        doc,
        os.path.join(FIG_DIR, "all_ratio.png"),
        "图 12  LSM / GD / RANSAC 三种算法拟合 RMSE 随离群点比例 p 的变化（T = 50）",
    )
    add_figure(
        doc,
        os.path.join(FIG_DIR, "all_deviation.png"),
        "图 13  LSM / GD / RANSAC 三种算法拟合 RMSE 随离群点偏离程度 D 的变化（T = 50）",
    )
    add_figure(
        doc,
        os.path.join(FIG_DIR, "all_samples.png"),
        "图 14  LSM / GD / RANSAC 三种算法拟合 RMSE 随样本总数 N 的变化（T = 50）",
    )

    doc.save(OUT)
    print("SAVED:", OUT)


if __name__ == "__main__":
    main()
