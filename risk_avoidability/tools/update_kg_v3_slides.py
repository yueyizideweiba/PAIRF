#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把知识图谱边界通道的改动与 1499 帧消融同步进 PPT。

改四页：
  10  3.3 总体框架 —— 换成两条通道的框架图，文字从"一条支路"改成"两条通道"。
  18  3.11 时序知识图谱（原理）—— 换成四联图（含边界通道面板），正文补一段
      边界通道与事件族触发状态。
  19  3.11 时序知识图谱：实测 —— 换成车道感知标签下的三臂配对结果，撤回旧的
      "仅边界 F1 更高"结论，如实写净损益取舍。
  29  4.9 消融实验 —— 表格从 20 窗口×4 数据集（样本量 80）换成 12 案例×125 帧
      （样本量 1499），新增"去边界门控"一行，结论段落改写。

用法：
    python tools/update_kg_v3_slides.py --deck docs/汇报_2026-12-12_可规避性框架.pptx --apply
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK = RGBColor(0x33, 0x3A, 0x42)
RED = RGBColor(0xC0, 0x00, 0x00)
FIGS = os.path.join(ROOT, "runs", "figs")


def find(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    return None


def find_by_text(prs, needle):
    for s in prs.slides:
        for sh in s.shapes:
            if sh.has_text_frame and needle in sh.text_frame.text:
                return s
    return None


def rewrite(shape, paras, size=14.0, lead=1.16):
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
            p.space_before = Pt(6)
        for text, red in runs:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(size)
            r.font.color.rgb = RED if red else INK
            r.font.name = "Times New Roman"


def replace_picture(slide, pic, path, left=None, top=None, width=None):
    left = pic.left if left is None else left
    top = pic.top if top is None else top
    width = pic.width if width is None else width
    pic._element.getparent().remove(pic._element)
    return slide.shapes.add_picture(path, left, top, width=width)


def set_table_cell(cell, text, size=12.5, bold=False, color=None):
    cell.text_frame.clear()
    p = cell.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.name = "Times New Roman"
    r.font.bold = bold
    if color is not None:
        r.font.color.rgb = color


def clone_row(table):
    tbl = table._tbl
    rows = tbl.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}tr")
    new_tr = copy.deepcopy(rows[-1])
    tbl.append(new_tr)
    n = len(table.rows)
    return table.rows[n - 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default=os.path.join(
        ROOT, "docs", "汇报_2026-12-12_可规避性框架.pptx"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    out = a.out or a.deck
    prs = Presentation(a.deck)

    # ================================================================ 第 10 页
    s10 = find_by_text(prs, "3.3 总体框架")
    if s10 is None:
        for sl in prs.slides:
            h = find(sl, 5)
            if h is not None and "3.3 总体框架" in h.text_frame.text:
                s10 = sl
                break
    if s10 is None:
        raise RuntimeError("找不到 3.3 总体框架页")
    top_intro = find(s10, 19)
    pic10 = find(s10, 20)
    cap10 = find(s10, 21)
    note10 = find(s10, 22)
    if not all((top_intro, pic10, cap10, note10)):
        raise RuntimeError("第 10 页结构与预期不符")

    rewrite(top_intro, [[
        ("        左侧五个阶段是方法的主体，第六阶段把控制量写回状态，形成闭环。"
         "右侧是时序知识图谱的两条独立通道：预算通道改风险预算 ε，边界通道独立于"
         "预算否决“安全”，两者都不直接出相态。六段串起来只做一件事：把“有没有"
         "风险”变成“有没有动作能躲开”——预测给分布，校准给覆盖率，求解给两个"
         "可规避水平。", False)]], size=14.0)

    left, top, width = pic10.left, pic10.top, pic10.width
    newpic = replace_picture(s10, pic10, os.path.join(FIGS, "fig_framework_slide_zh.png"),
                             left, top, width)
    h10 = Emu(newpic.height).inches
    cap10.top = Inches(Emu(top).inches + h10 + 0.05)
    rewrite(cap10, [[
        ("总体框架：六个阶段构成闭环；底部虚线框为知识图谱的两条独立通道——"
         "预算通道只输出 ε_eff(t)，边界通道独立于预算否决“安全”；细节见 3.9、4.9 节",
         False)]], size=12.5, lead=1.0)
    note10.top = Inches(Emu(cap10.top).inches + 0.40)
    rewrite(note10, [[
        ("读这张图只需认准一件事：相态只有一个出口——第四阶段的求解器。知识图谱的"
         "两条通道再强、预测再准，也只能改变预算、分布与是否满足第二条必要条件，"
         "不能直接给帧贴标签。这条约束避免了同一帧出现两个互相矛盾的相态，也是"
         "后文所有实验都能逐帧复核的前提。", False)]], size=14.0)

    # ================================================================ 第 18 页
    s18 = find_by_text(prs, "3.11 时序知识图谱")
    s18_cands = [sl for sl in prs.slides for sh in sl.shapes
                 if sh.has_text_frame and sh.text_frame.text.strip() == "3.11 时序知识图谱"]
    if s18_cands:
        s18 = s18_cands[0]
    body18 = find(s18, 19)
    pic18 = find(s18, 20)
    if not all((body18, pic18)):
        raise RuntimeError("第 18 页结构与预期不符")

    rewrite(body18, [
        [("        逐帧把场景转为知识图谱，对相邻快照做差分，得到四族事件：拓扑与"
          "关系事件在密集交通中本就频繁，属弱证据；感知事件对应真实的信息丢失，"
          "属中等证据；度量事件说明预测确实失准，是最强证据。事件的加权强度映射"
          "为风险预算的目标值，再由一阶跟踪滤波使预算跟随证据强度浮动，收紧快"
          "（0.4 s）、放松慢（2.5 s）。", False)],
        [("        此处修正的是早期实现中预算只收紧不放松的退化。若只减不增，"
          "highD 两帧、exiD 三帧即触及下界并保持恒定，四个数据集的预算轨迹逐点"
          "重合，时序知识图谱实际退化为与场景无关的倒计时，无从声称自适应。", False)],
        [("        本轮同时给边补上第二个属性：方向、车道带与可达性，车道感知面"
          "间距一旦越过物理制动距离即独立于预算否决“安全”（图 (d)）。四个证据"
          "族里，本轮仍只有拓扑族与关系族在触发，遮挡族离线默认关闭、度量族因"
          "帧对齐未触发——", False),
         ("事件机制本身的贡献有限，边界通道才是本轮改进的主体", True),
         ("，实测见下页。", False)],
    ], size=13.0)

    left18, top18 = pic18.left, pic18.top
    target_h = Inches(3.40)
    new_w18 = Emu(int(Emu(target_h) * (4422.0 / 1716.0)))
    new_left18 = Emu(int((prs.slide_width - new_w18) / 2))
    new_top18 = Inches(3.60)
    replace_picture(s18, pic18, os.path.join(FIGS, "fig_principle_kg_zh.png"),
                    new_left18, new_top18, new_w18)

    # ================================================================ 第 19 页
    s19 = prs.slides[18]
    cap19 = find(s19, 8)
    p1_19 = find(s19, 9)
    p2_19 = find(s19, 10)
    pic19 = find(s19, 11)
    if not all((cap19, p1_19, p2_19, pic19)):
        raise RuntimeError("第 19 页结构与预期不符")

    pic19_left, pic19_top = pic19.left, Inches(0.95)
    target_h19 = Inches(3.00)
    new_w19 = Emu(int(Emu(target_h19) * (3780.0 / 1230.0)))
    new_left19 = Emu(int((prs.slide_width - new_w19) / 2))
    newpic19 = replace_picture(s19, pic19, os.path.join(FIGS, "fig_gate_slide_zh.png"),
                               new_left19, pic19_top, new_w19)
    h19 = Emu(newpic19.height).inches
    y_cap = Emu(pic19_top).inches + h19 + 0.06
    cap19.top = Inches(y_cap)
    cap19.height = Inches(0.28)
    rewrite(cap19, [[
        ("三臂逐帧配对，同一 12 个案例、1500 帧：去掉知识图谱 / 仅事件族与预算 / "
         "完整框架（车道感知标签）", False)]], size=14.0, lead=1.0)

    y1 = y_cap + 0.34
    p1_19.top = Inches(y1)
    p1_19.height = Inches(1.15)
    rewrite(p1_19, [
        [("        只调预算移不动判别力：把预算从 0.01 扫到 0.15，漏危率几乎不变。"
          "原因在图本身——早期冲突边只按距离建，只带「近」这一条信息，无法区分"
          "同车道减速与邻道平行。", False)],
        [("        本轮把边改成携带方向、车道带与可达性：车道感知面间距一旦压过"
          "6 m/s² 全力制动、0.3 s 反应下的可制动距离即判越界；", False),
         ("安全因此要两条必要条件同时成立", True),
         ("。真值标签也换成车道感知面间距（<1 m），避免把邻道并行计为危险。", False)],
    ], size=13.0)

    p2_19.top = Inches(y1 + 1.22)
    p2_19.height = Inches(1.65)
    rewrite(p2_19, [
        [("        这是一次净损益的取舍，不是单向改善：", False),
         ("漏危率 15.4%→9.0%，提前预警率 96.3%→100%；代价是误报率 43.1%→64.2%，"
          "F1 34.8→28.5", True),
         ("。仅事件族与预算一行相对移除知识图谱几乎中性（F1 34.4 对 34.8）——单独"
          "调预算确实移不动判别力。", False)],
        [("        早期曾报告「仅边界」规则 F1 更高（53.8），这一结论依赖未修复的"
          "参与者共形校准与旧标签，", False),
         ("现已撤回", True),
         ("：车道感知标签下「仅边界」F1 仅 12.7，边界必须叠加在接触概率判据之上。",
          False)],
    ], size=13.0)

    # ================================================================ 第 29 页
    s29 = None
    for sl in prs.slides:
        head = find(sl, 5)
        if head is not None and "4.9 消融" in head.text_frame.text:
            s29 = sl
            break
    if s29 is None:
        raise RuntimeError("找不到 4.9 消融页")
    intro29 = find(s29, 15)
    caption29 = find(s29, 16)
    table_shape = find(s29, 17)
    body29 = find(s29, 18)
    if not all((intro29, caption29, table_shape, body29)):
        raise RuntimeError("第 29 页结构与预期不符")

    rewrite(intro29, [[
        ("        六个部件服务于不同的目标，用单一指标包装它们会得出错误结论。"
         "初版仅在四数据集各取 20 个窗口（样本量 80），样本量过小；下表改用 "
         "4.4 节的 12 个案例、每案例 125 帧（步长 2），样本量 1499，并把知识"
         "图谱的边界门控并入同一张表。", False)]], size=14.0)
    rewrite(caption29, [[
        ("逐组件消融（12 案例 × 125 帧，样本量 1499，车道感知标签；"
         "相态分布按 安全 / 预警 / 危险 / 发生）", False)]], size=13.0, lead=1.0)

    abl = json.load(open(os.path.join(ROOT, "runs", "ablation", "ablation_full.json"),
                         encoding="utf-8"))["variants"]
    rows = [
        ("完整方法（含边界门控）", "Full (ours)"),
        ("去边界门控", "Full − boundary gate"),
        ("移除 QTP（改匀速预测）", "w/o QTP (CV pred.)"),
        ("移除共形校准", "w/o conformal"),
        ("移除解析积分（改抽样）", "w/o analytic (MC)"),
        ("移除可达集模态外风险", "w/o reachability r_u"),
    ]
    tbl = table_shape.table
    # 表头 + 旧 5 行，共 6 行；需要 7 行（表头 + 新 6 行），补一行
    while len(tbl.rows) < len(rows) + 1:
        clone_row(tbl)
    PH_ORDER = ("safe", "warning", "danger", "occurrence")
    for i, (zh_name, key) in enumerate(rows):
        r = tbl.rows[i + 1]
        v = abl[key]
        ph = "/".join(str(v["phases"].get(k, 0)) for k in PH_ORDER)
        vals = [zh_name, "%.3f" % v["phase_entropy"], str(v["n_phases"]),
                "%.1f%%" % v["miss"], "%.1f%%" % v["fa"],
                "%.4f" % v["seed_std"] if v["seed_std"] else "0.0000", ph]
        for c, text in enumerate(vals):
            cell = r.cells[c]
            bold = (key == "Full (ours)")
            set_table_cell(cell, text, size=12.0, bold=bold)
    # 表头第 4/5 列由"平均接触概率/平均 Ae"改成"漏危率/误报率"
    hdr = tbl.rows[0]
    hdr_vals = ["变体", "相态熵", "相态数", "漏危率", "误报率", "跨种子标准差", "相态分布"]
    for c, text in enumerate(hdr_vals):
        set_table_cell(hdr.cells[c], text, size=12.0, bold=True)

    # 表格从 6 行（含表头）变成 8 行，视觉高度随行数线性增长；原先 6 行占 2.04in，
    # 新增两行后把表格框与下方正文一起下移，否则两者会在渲染时重叠。
    n_rows_new = len(rows) + 1
    row_h = Inches(2.04) / 6
    new_table_h = Emu(int(row_h * n_rows_new))
    table_shape.height = new_table_h
    body29.top = Inches(Emu(table_shape.top).inches + Emu(new_table_h).inches + 0.18)

    rewrite(body29, [
        [("        解析积分换来的是确定性：跨种子标准差由 0.0110 降至零；但漏危率"
          "同时由 25.1% 降到 9.6%，说明抽样估计不只是噪声，还带系统性偏差——样本"
          "量从 80 扩到 1499 后，这个结论与初版相反。", False)],
        [("        共形校准换来的是覆盖保证，不是判别力：关掉它漏危率由 9.6% 降到"
          "8.6%，数字上略有改善，但区间不再有定理保证，“可保证”三字因此失去"
          "数学内容。", False)],
        [("        边界门控（知识图谱）是一次净损益取舍：", False),
         ("漏危率 15.0%→9.6%，但误报率 43.1%→62.5%，F1 34.9→28.7", True),
         ("；highD 三案例零真实近碰，边界门控在那里只贡献误报。四个数据集没有一个"
          "全指标占优，用误报换召回是否值得取决于下游代价。", False)],
    ], size=12.5, lead=1.08)

    prs.save(out)
    print("→", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
