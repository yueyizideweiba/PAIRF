#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Copy the high-resolution v1 figure panels into the new figure folder.

The older v1 docx embedded downscaled copies (about 1000 px wide).  The
originals in ``figures/`` are 1.7k--5.8k px wide and are the actual sources of
the paper's rendered panels.  This script resizes them to at most 3200 px
(300 dpi at a typical 10.7 in full width) and stores them as PNG.
"""
from __future__ import annotations

import os
import shutil
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "docs", "paper", "figures")
os.makedirs(OUT, exist_ok=True)

SOURCES = {
    "fig2_qtp": "QTP框架1.png",
    "fig3_outofmode": "模态外接触风险.png",
    "fig4_field": "不同自车假设.png",
    "fig5_friction": "摩擦圆1.png",
    "fig6_phases": "分级2.png",
    "fig7_online": "知识图谱架构.png",
    "fig8_coverage": "覆盖率.png",
    "fig10_timeline": "相态演化.png",
    "fig11_case": "可规避集时序演化1.png",
    "fig12_gate": "fig_gate_arms_zh.png",
}

MAX_W = 3200
for name, src_name in SOURCES.items():
    if name == "fig2_qtp":
        # The newer, more complete six-mode QTP architecture diagram.
        p = os.path.join(ROOT, "docs", "修订图件", "结构与案例", "QTP模型框架.png")
        shutil.copy2(os.path.join(ROOT, "docs", "修订图件", "结构与案例", "QTP模型框架.svg"),
                     os.path.join(OUT, "fig2_qtp.svg"))
    else:
        p = os.path.join(SRC, src_name)
    im = Image.open(p)
    w, h = im.size
    if w > MAX_W:
        h = round(h * MAX_W / w)
        w = MAX_W
        im = im.resize((w, h), Image.LANCZOS)
    out = os.path.join(OUT, name + ".png")
    im.convert("RGB").save(out, optimize=True)
    print("%-18s <- %-24s %4dx%-4d -> %4dx%-4d" % (name, src_name, im.width, im.height, w, h))
