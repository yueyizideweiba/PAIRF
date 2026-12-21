#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把汇报稿 v2 使用的三张图与论文 docx 对齐，并同步对应图注。

汇报稿 docs/汇报_2026-12-12_可规避性框架_v2.pptx 与论文
docs/paper_2026-12-04.docx 必须共用同一份图片字节：

  图 3-1  框架      docs/figs/fig_framework_zh.png
  图 3-2  QTP       docs/figs/fig_principle_qtp_zh.png
  图 4-6  三臂配对  docs/figs/fig_gate_arms_zh.png

图 4-6 由四臂/AUC 版改为三臂版后，(b) 子图从“分数据集漏危/误报”
变成“相态构成”，因此图注与 4.7.2 节引用该子图的那句话要一并改。
文本改动同时回写 paper_v4.md（markdown 源）以免两者再次漂移。

用法：python tools/sync_docx_v2.py
"""
from __future__ import annotations

import hashlib
import io
import os
import sys

import docx
from docx.oxml.ns import qn
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
FIG = os.path.join(DOCS, "figs")
DOCX = os.path.join(DOCS, "paper_2026-12-04.docx")
MD = os.path.join(DOCS, "paper_v4.md")

# 图注首几字 → 图片文件
TARGETS = (
    ("图 3-1", "fig_framework_zh.png"),
    ("图 3-2", "fig_principle_qtp_zh.png"),
    ("图 4-6", "fig_gate_arms_zh.png"),
)

CAPTION_OLD = "(b) 分数据集的漏危率与误报率，highD 三案例无真实近碰，边界通道只贡献误报。"
CAPTION_NEW = ("(b) 三种判据下的相态构成，完整框架把约 19 个百分点的帧由安全移入预警"
               "（1500 帧，安全 52%→33%）。")

SENT_OLD = "分数据集看，这个取舍并不均匀（图 4-6b）。"
SENT_NEW = "分数据集看，这个取舍并不均匀。"


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def image_paragraph_before(d, cap_text: str):
    """返回图注段落之前、含图形的那一段。"""
    ps = d.paragraphs
    for i, p in enumerate(ps):
        # 图注以全角空格分隔编号与标题，正文引用没有这个空格
        if p.text.strip().startswith(cap_text + "　"):
            for j in range(i - 1, max(i - 6, -1), -1):
                if ps[j]._p.findall(".//" + qn("a:blip")):
                    return ps[j], p
            raise RuntimeError("图注前找不到图形：%s" % cap_text)
    raise RuntimeError("找不到图注：%s" % cap_text)


def swap(par, path: str) -> tuple[str, str]:
    """替换段落内图片字节，并按新宽高比修正显示尺寸（宽度保持不变）。"""
    blip = par._p.find(".//" + qn("a:blip"))
    rid = blip.get(qn("r:embed"))
    part = par.part.related_parts[rid]
    old = md5(part.blob)
    data = open(path, "rb").read()
    w, h = Image.open(io.BytesIO(data)).size
    part._blob = data
    new = md5(part.blob)

    for ext in par._p.iter(qn("wp:extent")):
        cx = int(ext.get("cx"))
        ext.set("cy", str(int(round(cx * h / w))))
    for ext in par._p.iter(qn("a:ext")):
        cx = int(ext.get("cx"))
        ext.set("cy", str(int(round(cx * h / w))))
    return old, new


def rep_run(par, old: str, new: str) -> int:
    n = 0
    for r in par.runs:
        if old in r.text:
            r.text = r.text.replace(old, new)
            n += 1
    return n


def main() -> int:
    d = docx.Document(DOCX)
    print("docx:", len(d.paragraphs), "paragraphs")

    for cap, name in TARGETS:
        par, capp = image_paragraph_before(d, cap)
        old, new = swap(par, os.path.join(FIG, name))
        print("%s  %s  %s -> %s  %s" % (cap, name, old[:8], new[:8],
                                        "OK" if new == md5(open(os.path.join(FIG, name), "rb").read()) else "FAIL"))

    # 图注与正文里指向旧 (b) 子图的说法
    n1 = n2 = 0
    for p in d.paragraphs:
        n1 += rep_run(p, CAPTION_OLD, CAPTION_NEW)
        n2 += rep_run(p, SENT_OLD, SENT_NEW)
    print("caption edits:", n1, " sentence edits:", n2)
    if n1 != 1 or n2 != 1:
        raise RuntimeError("替换次数异常，停止保存")

    d.save(DOCX)
    print("saved", DOCX)

    # markdown 源同步
    md = open(MD, encoding="utf-8").read()
    m1 = md.count(CAPTION_OLD)
    m2 = md.count(SENT_OLD)
    md = md.replace(CAPTION_OLD, CAPTION_NEW).replace(SENT_OLD, SENT_NEW)
    open(MD, "w", encoding="utf-8").write(md)
    print("md edits:", m1, m2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
