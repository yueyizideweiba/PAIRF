#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把时序知识图谱的实测结果加进 PPT。

做三件事：
  1. 在第 18 页（3.11 时序知识图谱）之后插入一页"实测"，放 2x2 的四面板图：
     预算轨迹 / 分数据集分布 / 相态迁移矩阵 / 各案例改变帧数。
  2. 4.9 消融页补一句：知识图谱的控制变量是预算不是部件，单独做了配对实验，
     并给出三个数（预算中位、升级帧占比、准确率无可测改善）。
  3. 不改动其余页。

用法：
    python tools/add_kg_slide.py --deck docs/汇报_2026-12-12_可规避性框架.pptx \
        --out docs/汇报_2026-12-12_可规避性框架_kg.pptx --apply
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK = RGBColor(0x33, 0x3A, 0x42)
RED = RGBColor(0xC0, 0x00, 0x00)
MUTED = RGBColor(0x6B, 0x72, 0x80)

AFTER = 18          # 新页插在第 18 页之后（1 基）


def find(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    return None


def set_title(slide, text):
    head = find(slide, 5)
    line = find(slide, 6)
    if head is None:
        raise RuntimeError("找不到标题框")
    tf = head.text_frame
    p = tf.paragraphs[0]
    runs = p.runs
    runs[0].text = text
    for r in list(runs[1:]):
        r._r.getparent().remove(r._r)
    n = len(text)
    head.width = Inches(min(12.6, 0.30 * n + 0.5))
    if line is not None:
        line.width = Inches(min(4.6, 0.30 * n))


def add_prose(slide, x, y, w, h, paras, size=15.0, lead=1.18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, (parts, sz) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = lead
        if i:
            p.space_before = Pt(4)
        for text, red in parts:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(sz or size)
            r.font.color.rgb = RED if red else INK
            r.font.name = "Times New Roman"
    return tb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=os.path.join(ROOT, "runs", "figs",
                                                 "fig_kg_slide2_zh.png"))
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    prs = Presentation(a.deck)
    src = prs.slides[AFTER - 1]                     # 3.11 方法页
    new = prs.slides.add_slide(prs.slide_layouts[0])

    # 标题与细线用原页的元素复制，颜色字号自动跟着模板走
    for sh in src.shapes:
        if sh.shape_id in (5, 6):
            new.shapes._spTree.append(copy.deepcopy(sh._element))
    set_title(new, "3.11 时序知识图谱：实测")

    # 图：12.4 x 4.9 的 2x2 版，放到 11.55 in 宽，等比 4.56 in 高
    pw = 11.55
    pic = new.shapes.add_picture(a.fig, Inches((13.333 - pw) / 2), Inches(0.98),
                                 width=Inches(pw))
    cap_y = 0.98 + pic.height / 914400.0 + 0.04
    cap = new.shapes.add_textbox(Inches(0.47), Inches(cap_y), Inches(12.40),
                                 Inches(0.28))
    cap.text_frame.word_wrap = True
    cp = cap.text_frame.paragraphs[0]
    cr = cp.add_run()
    cr.text = ("同一 12 个案例、1500 帧，只切换风险预算：关=固定 0.05，开=知识图谱跟踪；"
               "两臂逐帧配对")
    cr.font.size = Pt(14.0)
    cr.font.bold = True
    cr.font.color.rgb = INK

    add_prose(new, 0.50, cap_y + 0.34, 12.35, 1.6, [
        ([("       预算中位由 0.0500 降到 0.0330，最低 0.0207，从未触及下界；逐帧步进中"
           "52.6% 是回升，", False),
          ("12 条轨迹全部出现过局部回弹——这是它区别于倒计时的直接证据", True),
          ("。exiD 最紧（0.0262）、rounD 最松（0.0397），次序与各数据集的结构事件多寡一致。", False)], 14)
    ])
    add_prose(new, 0.50, cap_y + 1.10, 12.35, 1.4, [
        ([("       1500 帧中 59 帧（3.9%）相态升级，无一例反向；52 帧的接触概率本就落在基线以内，"
           "是预算下探把它挤出了安全相。", False),
          ("这 3.9% 不是「更准」，而是「更保守」", True),
          ("：改变帧的已兑现误差与其余帧无显著差异（分数据集 p 均 > 0.1）。", False)], 14)
    ])

    # 移到 3.11 之后
    lst = prs.slides._sldIdLst
    elems = list(lst)
    lst.remove(elems[-1])
    lst.insert(AFTER, elems[-1])

    # 4.9 消融页补一句
    abl = None
    for s in prs.slides:
        head = find(s, 5)
        if head is not None and "4.9 消融" in head.text_frame.text:
            abl = s
            break
    if abl is None:
        raise RuntimeError("找不到 4.9 消融页")
    # 表格上移、行高压到 0.34，正文起点提前并把字号收到 13，给新增段落腾出位置
    tbl = find(abl, 17)
    tbl.top = Inches(2.52)
    for r in tbl.table.rows:
        r.height = Inches(0.34)
    body = find(abl, 18)
    body.top = Inches(4.78)
    for para in body.text_frame.paragraphs:
        para.line_spacing = 1.10
        for run in para.runs:
            run.font.size = Pt(13.0)
    tf = body.text_frame
    p = tf.add_paragraph()
    p.line_spacing = 1.16
    p.space_before = Pt(6)
    p.line_spacing = 1.10
    for text, red in [("       时序知识图谱不在这张表里：它的控制变量是预算而非部件，"
                       "单独做了配对实验（3.11）。", False),
                      ("预算中位 0.033、3.9% 的帧相态升级，判别准确率没有可测的改善",
                       True),
                      ("——一条写进论文的否定性结论。", False)]:
        r = p.add_run()
        r.text = text
        r.font.size = Pt(13.0)
        r.font.color.rgb = RED if red else INK
        r.font.name = "Times New Roman"

    prs.save(a.out)
    print("→", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
