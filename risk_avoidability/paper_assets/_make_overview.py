# -*- coding: utf-8 -*-
"""把建议进正文的 12 张图排成一张总览图，便于一眼核对。"""
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = r"D:\risk_avoidability\paper_assets"
OUT = os.path.join(ROOT, "00_论文图件总览.png")

FIG = [
    ("Fig.1  四类场景风险成因", ["05_supplementary/fig_principle_scenarios_en.png"]),
    ("Fig.2  总体框架", ["01_framework/研究总体框架.png", "01_framework/fig_framework_en.png"]),
    ("Fig.3  四级判别几何", ["02_method/fig_principle_avoidable_set_en.png"]),
    ("Fig.4  QTP + 共形校准", ["02_method/QTP模型框架.png", "02_method/fig_principle_conformal_en.png"]),
    ("Fig.5  解析 vs 计数估计", ["02_method/fig_extra_resolution_en.png"]),
    ("Fig.6  KG 结构与预算", ["02_method/时序知识图谱框架.png", "03_results/fig_kg_epsilon_en.png"]),
    ("Fig.7  边界通道", ["03_results/fig_gate_arms_en.png"]),
    ("Fig.8  可规避动作集收缩", ["04_cases/fig_avoidable_set_rounD_en.png"]),
    ("Fig.9  三种自车假设的场", ["04_cases/fig_field_threeway_en.png"]),
    ("Fig.10 对比 ROC / 指标 / 提前量", ["03_results/holdout_roc_en.png", "03_results/holdout_metrics_en.png"]),
    ("Fig.11 消融", ["03_results/fig_ablation_en.png"]),
    ("Fig.12 案例时序", ["03_results/holdout_timeline_en.png", "03_results/fig_extra_phase_timeline_en.png"]),
]

CW, CH, PAD, TOP = 660, 400, 18, 34
COLS = 3
rows = (len(FIG) + COLS - 1) // COLS
W = COLS * (CW + PAD) + PAD
H = rows * (CH + TOP + PAD) + PAD
canvas = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(canvas)
font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
small = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 15)

for i, (label, paths) in enumerate(FIG):
    r, c = divmod(i, COLS)
    x0 = PAD + c * (CW + PAD)
    y0 = PAD + r * (CH + TOP + PAD) + TOP
    draw.text((x0, y0 - TOP + 6), label, fill="#1f3b57", font=font)
    # 取第一张存在的主图，等比缩放居中
    for p in paths:
        fp = os.path.join(ROOT, p.replace("/", os.sep))
        if os.path.isfile(fp):
            im = Image.open(fp).convert("RGB")
            im.thumbnail((CW - 6, CH - 6))
            canvas.paste(im, (x0 + (CW - im.width) // 2, y0 + (CH - im.height) // 2))
            break
    draw.rectangle([x0, y0, x0 + CW, y0 + CH], outline="#c9d6e2", width=2)

canvas.save(OUT, "PNG")
print(OUT, canvas.size)
