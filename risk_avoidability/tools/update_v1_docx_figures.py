#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Replace the 12 embedded v1 figures with the improved/high-resolution set.

The paper keeps the same image relationships (image1..image12).  Figures 1 and 9
get new content; the remaining figures are the 300-dpi source renders already
used by the high-resolution figure package.  Figure 1 keeps its aspect ratio;
Figure 9 becomes the 2x2 ROC panel and therefore needs a new display height.
"""
from __future__ import annotations

import os
import shutil
import zipfile

import docx
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCX = os.path.join(ROOT, "docs", "paper", "v1_revised.docx")
FIG = os.path.join(ROOT, "docs", "paper", "figures")
BACKUP = os.path.join(ROOT, "docs", "paper", "_v1_revised_round5_figures_backup.docx")

NEW = [
    "fig1_framework.png",
    "fig2_qtp.png",
    "fig3_outofmode.png",
    "fig4_field.png",
    "fig5_friction.png",
    "fig6_phases.png",
    "fig7_online.png",
    "fig8_coverage.png",
    "fig9_strong_roc.png",
    "fig10_timeline.png",
    "fig11_case.png",
    "fig12_gate.png",
]

shutil.copy2(DOCX, BACKUP)

# Replace the embedded PNG payloads without disturbing relationships or XML.
tmp = DOCX + ".tmp"
with zipfile.ZipFile(DOCX, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename.startswith("word/media/image") and item.filename.endswith(".png"):
            # Extract the image number and replace it with the matching panel.
            stem = os.path.splitext(os.path.basename(item.filename))[0]
            num = int(stem.replace("image", ""))
            if 1 <= num <= 12:
                data = open(os.path.join(FIG, NEW[num - 1]), "rb").read()
        zout.writestr(item, data)
os.replace(tmp, DOCX)

d = docx.Document(DOCX)

# Figures 2 and 9 have new content/aspect; keep their old widths and set
# heights to the new aspects.
shape2 = d.inline_shapes[1]
im2 = Image.open(os.path.join(FIG, "fig2_qtp.png"))
shape2.height = int(round(shape2.width / (im2.width / im2.height)))
shape9 = d.inline_shapes[8]
im9 = Image.open(os.path.join(FIG, "fig9_strong_roc.png"))
shape9.height = int(round(shape9.width / (im9.width / im9.height)))

# Replace only the descriptive run of each caption, preserving the figure number.
def set_caption(prefix, text):
    for p in d.paragraphs:
        if p.text.startswith(prefix):
            assert len(p.runs) >= 3 and p.runs[2].text.startswith("　"), (prefix, p.runs)
            p.runs[2].text = "　" + text
            return
    raise KeyError(prefix)

set_caption(
    "图 1　",
    "动作条件可规避性表征与在线决策的三层结构。风险估计层由 QTP 的 6 个模态与模态外质量出发，"
    "经分裂共形校准后，在固定动作下以闭式高斯积分、一阶 Gauss–Markov 相关块与可达集模态外风险计算接触概率；"
    "可规避性决策层在摩擦圆与车辆能力约束下构造舒适、紧急两层动作集合，取最小接触概率得到 A_c、A_e，"
    "并据此判为安全、预警、危险或不可规避；在线更新层以时序知识图谱提供风险预算与车道语义制动边界两类证据，"
    "只进入风险阈值与保持动作门控，不产生相态；点线表示执行后的状态回写。"
)
set_caption(
    "图 2　",
    "QTP 的输入、编码器、解码器与多模态输出。输入包括历史轨迹、交互图、目标车局部坐标与速度基线；"
    "编码器以三层因果空洞卷积与末帧交叉注意力融合邻居，解码器用 6 个可学习模态查询输出分类头与"
    "分位数残差头；右下为多模态走向与位置区间示意。"
)
set_caption(
    "图 9　",
    "四个数据集上本文方法与四个经典基线、TTC+QTP、Ru-Prob、GLR-C、GSSM 与逐时峰值的 ROC 曲线；"
    "竖虚线为 10% 误报预算。"
    "各方法的逐数据集 AUC 见表 3。"
)
d.save(DOCX)
print("saved", DOCX, os.path.getsize(DOCX))
