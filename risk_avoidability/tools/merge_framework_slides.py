#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 PPT 的框架图两页（第 7、8 页）合并为一页。

用户把 docx 图 3-1（四联图）与幻灯片横版框架图并排放在第 7、8 页做对比。
现在两者已融合为同一张四联图（runs/figs/fig_framework_zh.png，8.6×6.9 in，
字号相对放大，正文与幻灯片共用），因此第 8 页只保留一份重复内容就不再需要。

做法：第 7 页换成融合后的图，正文改写成"六阶段闭环 + 知识图谱两条通道"，
补图注；删除第 8 页及其在 sldIdLst 中的条目。

用法：
    python tools/merge_framework_slides.py --apply
"""
from __future__ import annotations

import argparse
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECK = os.path.join(ROOT, "docs", "汇报_2026-12-12_可规避性框架.pptx")
FIGS = os.path.join(ROOT, "runs", "figs")
INK = RGBColor(0x33, 0x3A, 0x42)
RED = RGBColor(0xC0, 0x00, 0x00)


def find(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    return None


def rewrite(shape, paras, size=12.5, lead=1.28, space=8):
    tf = shape.text_frame
    tf.word_wrap = True
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    first = tf.paragraphs[0]
    for r in list(first.runs):
        r._r.getparent().remove(r._r)
    for i, runs in enumerate(paras):
        p = first if i == 0 else tf.add_paragraph()
        p.line_spacing = lead
        if i:
            p.space_before = Pt(space)
        for text, red in runs:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(size)
            r.font.color.rgb = RED if red else INK
            r.font.name = "Times New Roman"


def drop_slide(prs, idx):
    sldIdLst = prs.slides._sldIdLst
    ids = list(sldIdLst)
    sldId = ids[idx]
    rId = sldId.rId
    sldIdLst.remove(sldId)
    prs.part.drop_rel(rId)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default=DECK)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    prs = Presentation(a.deck)

    s = prs.slides[6]
    assert "3 研究方法" in find(s, 5).text_frame.text, "第 7 页不是框架页"
    body = find(s, 19)
    pic = find(s, 2)
    cap = find(s, 21)

    # 幻灯版框架图：同一份四联内容，画布 10.8x6.9、字号放大；整幅铺在版心，
    # 左侧正文栏取消——图本身带分区标题与说明，不需要再复述一遍。
    body._element.getparent().remove(body._element)
    w = Inches(9.34)
    h = Emu(int(Emu(w) * 6.9 / 10.8))
    left = Emu(int((prs.slide_width - w) / 2))
    pic._element.getparent().remove(pic._element)
    s.shapes.add_picture(os.path.join(FIGS, "fig_framework_slide_zh.png"),
                         left, Inches(0.86), width=w, height=h)

    cap.left, cap.top = Inches(0.55), Inches(6.92)
    cap.width, cap.height = Inches(12.2), Inches(0.30)
    rewrite(cap, [[
        ("总体框架：六个阶段构成闭环；知识图谱侧向接入，预算通道给出 ε_eff(t)、"
         "边界通道独立于预算否决“安全”，相态只由第四阶段求解器给出", False)]],
        size=10.0, lead=1.0)

    drop_slide(prs, 7)     # 删除原第 8 页

    out = a.deck if a.apply else a.deck.replace(".pptx", "_merged.pptx")
    prs.save(out)
    print("→", out, "slides", len(prs.slides))
    return 0


if __name__ == "__main__":
    sys.exit(main())
