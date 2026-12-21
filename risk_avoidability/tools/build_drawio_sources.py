#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the v1 paper's drawio source package.

Figure 1 is a true vector redraw of the three-layer framework.  Figures 2--12
are drawio containers with the high-resolution rendered panels embedded as
data URIs; this is the same convention used by the authors' journal figure
package (\"vector frame + embedded data panels\").  The Python source for every
rendered panel remains in tools/ and figures/.
"""
from __future__ import annotations

import base64
import html
import os
import re
from xml.sax.saxutils import escape

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "paper", "figures")
OUT = os.path.join(ROOT, "docs", "paper", "drawio")
os.makedirs(OUT, exist_ok=True)

# figure number -> (image basename, drawio basename)
FIGURES = [
    (1, "fig1_framework", "fig01_framework"),
    (2, "fig2_qtp", "fig02_qtp"),
    (3, "fig3_outofmode", "fig03_outofmode"),
    (4, "fig4_field", "fig04_field"),
    (5, "fig5_friction", "fig05_friction"),
    (6, "fig6_phases", "fig06_phases"),
    (7, "fig7_online", "fig07_online"),
    (8, "fig8_coverage", "fig08_coverage"),
    (9, "fig9_strong_roc", "fig09_roc"),
    (10, "fig10_timeline", "fig10_timeline"),
    (11, "fig11_case", "fig11_case"),
    (12, "fig12_gate", "fig12_gate"),
]


def wrap_drawio(cells: str, page_w: int, page_h: int, name: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<mxfile host="app.diagrams.net" modified="2026-12-16T00:00:00.000Z" '
        'agent="drawio-desktop" version="24.0.0">'
        '<diagram id="%s" name="%s">'
        '<mxGraphModel dx="%d" dy="%d" grid="0" gridSize="10" guides="1" '
        'tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
        'pageWidth="%d" pageHeight="%d" math="0" shadow="0">'
        '<root><mxCell id="0"/><mxCell id="1" parent="0"/>%s</root>'
        '</mxGraphModel></diagram></mxfile>\n'
    ) % (name, name, page_w, page_h, page_w, page_h, cells)


def image_drawio(num, image_base, name):
    path = os.path.join(FIG, image_base + ".png")
    im = Image.open(path)
    w, h = im.size
    b64 = base64.b64encode(open(path, "rb").read()).decode("ascii")
    page_w = 1600
    page_h = round(page_w * h / w)
    style = (
        "shape=image;verticalLabelPosition=bottom;verticalAlign=top;"
        "imageAspect=0;aspect=fixed;image=data:image/png;base64," + b64 + ";"
    )
    cells = (
        '<mxCell id="2" value="" style="%s" vertex="1" parent="1">'
        '<mxGeometry x="0" y="0" width="%d" height="%d" as="geometry"/></mxCell>'
    ) % (html.escape(style, quote=True), page_w, page_h)
    return wrap_drawio(cells, page_w, page_h, name)


def svg_drawio(image_base, name):
    path = os.path.join(FIG, image_base + ".svg")
    text = open(path, encoding="utf-8").read()
    m = re.search(r'<svg[^>]*\bwidth="([0-9.]+)pt"[^>]*\bheight="([0-9.]+)pt"', text)
    w, h = (float(m.group(1)), float(m.group(2))) if m else (849.6, 407.808)
    b64 = base64.b64encode(open(path, "rb").read()).decode("ascii")
    page_w = 1600
    page_h = round(page_w * h / w)
    style = ("shape=image;verticalLabelPosition=bottom;verticalAlign=top;"
             "imageAspect=0;aspect=fixed;image=data:image/svg+xml;base64," + b64 + ";")
    cells = ('<mxCell id="2" value="" style="%s" vertex="1" parent="1">'
             '<mxGeometry x="0" y="0" width="%d" height="%d" as="geometry"/></mxCell>'
             % (html.escape(style, quote=True), page_w, page_h))
    return wrap_drawio(cells, page_w, page_h, name)


def fig1_vector():
    # Coordinates mirror the matplotlib layout and are scaled to a 1100x1020 page.
    S = 10.0
    cells = []
    cid = 2

    def add(style, x, y, w, h, value="", parent="1"):
        nonlocal cid
        cid += 1
        cells.append(
            '<mxCell id="%d" value="%s" style="%s" vertex="1" parent="%s">'
            '<mxGeometry x="%.1f" y="%.1f" width="%.1f" height="%.1f" as="geometry"/>'
            '</mxCell>' % (cid, escape(value), style, parent, x * S, (100 - (y + h)) * S,
                           w * S, h * S)
        )
        return cid

    def edge(src, dst, style, value="", label_style="", points=None):
        nonlocal cid
        cid += 1
        st = ("edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;"
              "jettySize=auto;html=1;endArrow=block;endFill=1;" + style)
        if value:
            st += "fontSize=11;fontFamily=Microsoft YaHei;labelBackgroundColor=#FFFFFF;" + label_style
        pts = ""
        if points:
            pts = '<Array as="points">' + "".join(
                '<mxPoint x="%.1f" y="%.1f"/>' % (px * S, (100 - py) * S)
                for px, py in points
            ) + "</Array>"
        cells.append(
            '<mxCell id="%d" value="%s" style="%s" edge="1" parent="1" '
            'source="%d" target="%d"><mxGeometry relative="1" as="geometry">%s'
            '</mxGeometry></mxCell>' % (cid, escape(value), html.escape(st, quote=True), src, dst, pts)
        )

    # Layer bands (coordinates in the same units as Figure 1's matplotlib layout)
    for x, y, w, h, fc, ec in [
        (8, 70, 90, 26, "#EDF5FC", "#7EA6CA"),
        (8, 37, 90, 27, "#EEF8EF", "#8BB594"),
        (8, 6, 90, 24, "#FCF6E8", "#C2A56A"),
    ]:
        add("rounded=1;whiteSpace=wrap;html=1;arcSize=4;fillColor=%s;strokeColor=%s;"
            "strokeWidth=1.0;opacity=100;" % (fc, ec), x, y, w, h)

    # Left layer labels, rotated
    for y, text, color in [(83, "风险估计层", "#1F4E79"),
                           (50.5, "可规避性决策层", "#2E6B3A"),
                           (18, "在线更新层", "#7A5A1E")]:
        add("text;html=1;align=center;verticalAlign=middle;strokeColor=none;"
            "fillColor=none;fontColor=%s;fontSize=16;fontStyle=1;"
            "fontFamily=Microsoft YaHei;rotation=270;" % color,
            2.0, y - 10, 4.2, 20, text)

    # Boxes
    box_style = ("rounded=1;whiteSpace=wrap;html=1;arcSize=8;fillColor=%s;"
                 "strokeColor=%s;strokeWidth=1.2;fontColor=#172B3A;fontSize=13;"
                 "fontFamily=Microsoft YaHei;align=center;verticalAlign=middle;spacing=3;")
    def box(x, y, w, h, value, fc, ec):
        return add(box_style % (fc, ec), x, y, w, h, value)

    A = box(11, 80, 17, 10, "场景输入与接触几何<br>轨迹 · 车道 · 车辆尺寸", "#DCEAF7", "#5C88B5")
    B = box(32, 80, 18, 10, "QTP 多模态预测<br>6 模态 + 模态外质量", "#DCEAF7", "#5C88B5")
    C = box(54, 80, 15, 10, "分裂共形校准<br>逐步残差 → 等效尺度", "#DCEAF7", "#5C88B5")
    D = box(75, 77, 20, 16,
            "动作条件接触概率<br>P<sub>hit</sub>(u)"
            "<br>闭式积分 · 相关块<br>可达集模态外风险", "#D2E5F5", "#4A79A8")
    E = box(11, 47, 17, 11, "摩擦圆与车辆能力<br>候选动作库", "#DDEEDF", "#5F916A")
    F = box(32, 47, 19, 11, "两层嵌套动作集<br>U<sub>c</sub> ⊂ U<sub>e</sub>", "#DDEEDF", "#5F916A")
    G = box(54, 44.5, 20, 16,
            "两级可规避水平<br>A<sub>c</sub>=1−min P<sub>hit</sub>(u), u∈U<sub>c</sub>"
            "<br>A<sub>e</sub>=1−min P<sub>hit</sub>(u), u∈U<sub>e</sub>",
            "#D2E8D6", "#4D855A")
    H = box(77, 47, 18, 11, "四级相态<br>安全 · 预警<br>危险 · 不可规避", "#C9E2CD", "#4D855A")
    I = box(11, 15, 18, 11, "时序知识图谱<br>快照 · 事件 · 语义边", "#F3E7CA", "#A9894C")
    J = box(34, 17, 22, 9, "风险预算跟踪<br>一阶滤波 + 回弹", "#F6ECDA", "#A9894C")
    K = box(63, 17, 22, 9, "车道语义制动边界<br>越界否决", "#F6ECDA", "#A9894C")

    # Main chain
    edge(A, B, "strokeColor=#39536A;strokeWidth=1.2;", "")
    edge(B, C, "strokeColor=#39536A;strokeWidth=1.2;", "")
    edge(C, D, "strokeColor=#39536A;strokeWidth=1.2;", "")
    edge(E, F, "strokeColor=#39536A;strokeWidth=1.2;", "")
    edge(F, G, "strokeColor=#39536A;strokeWidth=1.2;", "")
    edge(G, H, "strokeColor=#39536A;strokeWidth=1.2;", "")
    edge(I, J, "strokeColor=#8B6B2E;strokeWidth=1.1;", "")
    edge(J, K, "strokeColor=#8B6B2E;strokeWidth=1.1;", "")

    # Output arrows and evidence
    edge(D, H, "strokeColor=#5C88B5;strokeWidth=1.1;", "P<sub>hit</sub>(u)",
         "exitX=0.5;exitY=1;entryX=0.5;entryY=0;")
    edge(F, D, "strokeColor=#5C88B5;strokeWidth=1.0;dashed=1;dashPattern=4 2;",
         "候选动作 u", "exitX=0.5;exitY=0;entryX=0.5;entryY=1;")
    edge(J, G, "strokeColor=#8B6B2E;strokeWidth=1.0;dashed=1;dashPattern=4 2;",
         "预算 ε<sub>eff</sub>", "exitX=0.5;exitY=0;entryX=0.5;entryY=1;")
    edge(K, H, "strokeColor=#8B6B2E;strokeWidth=1.0;dashed=1;dashPattern=4 2;",
         "边界否决", "exitX=0.5;exitY=0;entryX=0.5;entryY=1;")

    # Closed-loop state write-back.  Points are in the same 0-100 drawing space.
    edge(H, A, "strokeColor=#8A9AA6;strokeWidth=0.9;dashed=1;dashPattern=1 2;",
         "执行后状态回写",
         "exitX=1;exitY=0.5;entryX=0.5;entryY=0;fontColor=#6F808C;",
         points=[(100.6, 52.5), (100.6, 98.0), (19.5, 98.0)])

    # Notes and legend
    add("text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;"
        "fontColor=#7A5A1E;fontSize=12;fontFamily=Microsoft YaHei;",
        55, 8.0, 60, 4, "只提供预算与边界两类证据；不产生相态，不替代风险估计")
    add("text;html=1;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;"
        "fontColor=#2E6B3A;fontSize=12;fontFamily=Microsoft YaHei;",
        68, 40.0, 28, 4, "输出：动作集合 + A<sub>c</sub>,A<sub>e</sub> + 相态")
    add("text;html=1;align=left;verticalAlign=middle;strokeColor=none;fillColor=none;"
        "fontColor=#39536A;fontSize=11;fontFamily=Microsoft YaHei;",
        8, 0.4, 80, 3.5, "实线：主计算链　虚线：在线证据　点线：状态回写")

    return wrap_drawio("".join(cells), 1100, 1020, "fig01_framework")


def main():
    for num, image_base, name in FIGURES:
        if num == 1:
            xml = fig1_vector()
        elif num == 2:
            xml = svg_drawio(image_base, name)
        else:
            xml = image_drawio(num, image_base, name)
        p = os.path.join(OUT, name + ".drawio")
        open(p, "w", encoding="utf-8").write(xml)
        print("wrote", p, len(xml))
    print("done")


if __name__ == "__main__":
    main()
