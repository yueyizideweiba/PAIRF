#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把"知识图谱作为判据第二条通道"的实测结果换进 PPT。

改两页：
  19  3.11 时序知识图谱：实测 —— 换成三面板图（判据对比 / 分数据集漏危 / 工作点），
      正文改为"只调预算移不动判别力 → 补边界边 → 三臂结果"。
  29  4.9 消融实验 —— 末尾补一段三臂消融（知识图谱的消融不在这张表里）。

用法：
    python tools/update_gate_slides.py --deck docs/汇报_2026-12-12_可规避性框架.pptx --apply
"""
from __future__ import annotations

import argparse
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK = RGBColor(0x33, 0x3A, 0x42)
RED = RGBColor(0xC0, 0x00, 0x00)

SLIDE_FIG = os.path.join(ROOT, "runs", "figs", "fig_gate_slide_zh.png")


def find(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    return None


def rewrite(shape, paras, size=14.0, lead=1.16):
    """把 textbox 的内容整体换掉；paras 是 [(文本, 是否红字), ...] 的段落列表。"""
    tf = shape.text_frame
    tf.word_wrap = True
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    first = tf.paragraphs[0]
    for r in list(first.runs):
        r._r.getparent().remove(r._r)
    made = []
    for i, runs in enumerate(paras):
        p = first if i == 0 else tf.add_paragraph()
        p.line_spacing = lead
        if i:
            p.space_before = Pt(6)
        for text, red in runs:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(size)
            r.font.color.rgb = RED if red else INK
            r.font.name = "Times New Roman"
        made.append(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default=os.path.join(ROOT, "docs",
                                                   "汇报_2026-12-12_可规避性框架.pptx"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    out = a.out or a.deck

    prs = Presentation(a.deck)

    # ---------------- 第 19 页：实测
    s = prs.slides[18]
    pic = find(s, 7)
    cap = find(s, 8)
    p1 = find(s, 9)
    p2 = find(s, 10)
    if not all((pic, cap, p1, p2)):
        raise RuntimeError("第 19 页结构与预期不符")

    # 换图：11.55 in 宽，等比 2.84 in 高
    left, top, width = pic.left, Inches(0.98), Inches(11.55)
    pic._element.getparent().remove(pic._element)
    newpic = s.shapes.add_picture(SLIDE_FIG, left, top, width=width)
    h = Emu(newpic.height).inches
    cap.top = Inches(0.98 + h + 0.04)
    cap.height = Inches(0.28)
    rewrite(cap, [[("三臂逐帧配对，同一 12 个案例、1500 帧：去掉知识图谱 / 只保留预算跟踪 / 完整框架", False)]],
            size=14.0, lead=1.0)

    y1 = 0.98 + h + 0.38
    p1.top = Inches(y1)
    p1.height = Inches(1.15)
    rewrite(p1, [
        [("       只调预算移不动判别力：把预算从 0.01 扫到 0.15，漏危率始终在 15% 上下。"
          "原因在图本身——冲突边只按距离建，只带「近」这一条信息。", False)],
        [("       改法是给 ego 与每个参与者的边补上物理制动边界：6 m/s² 全力制动、0.3 s 反应下的"
          "可制动距离被间距压过，即越界；", False),
         ("安全因此要两条必要条件同时成立", True), ("。", False)],
    ], size=14.0)

    p2.top = Inches(y1 + 1.22)
    p2.height = Inches(1.55)
    rewrite(p2, [
        [("       漏危率 48.4%→7.1%，召回 51.6%→92.9%，精度 24.9%→29.1%，F1 33.6→44.3；"
          "代价是告警率 36.2%→52.8%。", False),
         ("边界概率是双峰的（0 或 0.96），阈值在 0.2–0.8 之间几乎不改结果", True), ("。", False)],
        [("       只给边界、不要求接触概率的规则 F1 反而更高（53.8），说明代理标签偏向「接近」——",
          False),
         ("这是标签的偏差，不是边界可以取代机会约束", True), ("。", False)],
    ], size=14.0)

    # ---------------- 第 29 页：消融
    abl = None
    for sl in prs.slides:
        head = find(sl, 5)
        if head is not None and "4.9 消融" in head.text_frame.text:
            abl = sl
            break
    if abl is None:
        raise RuntimeError("找不到 4.9 消融页")
    body = find(abl, 18)
    if body is None:
        raise RuntimeError("找不到消融页正文")
    tf = body.text_frame
    # 旧段落把知识图谱的结论写成"判别准确率没有可测的改善"，与新结果冲突，整段删掉
    for p in list(tf.paragraphs):
        txt = "".join(r.text for r in p.runs)
        if "时序知识图谱不在这张表里" in txt or "判别准确率没有可测的改善" in txt:
            p._p.getparent().remove(p._p)
    for p in tf.paragraphs:
        p.line_spacing = 1.02
        for r in p.runs:
            r.font.size = Pt(12.5)
    p = tf.add_paragraph()
    p.line_spacing = 1.06
    p.space_before = Pt(4)
    for text, red in [
            ("       知识图谱不在这张表里：它的协议不同（12 案例 1500 帧、逐帧配对），"
             "消融单独做成三臂——去掉它、只留预算、完整。", False),
            ("漏危率 48.4% → 44.5% → 7.1%，精度 24.9% → 24.6% → 29.1%",
             True),
            ("：只留预算几乎无用，第二条通道才是贡献所在。", False)]:
        r = p.add_run()
        r.text = text
        r.font.size = Pt(12.5)
        r.font.color.rgb = RED if red else INK
        r.font.name = "Times New Roman"

    prs.save(out)
    print("→", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
