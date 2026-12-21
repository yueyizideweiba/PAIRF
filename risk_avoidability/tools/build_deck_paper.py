#!/usr/bin/env python
"""按五章论文重做汇报 PPT（≤30 页，16:9，武大模板的朴实风）。

版式约定（与 谢宇瀚_20261114.pptx 一致）：
  灰黑标题 22 pt + 一条细横线；正文叙述体 13.5 pt；关键结论用赭红；
  三线表（顶线、表头线、底线，无竖线无底纹）；图下一行加粗居中图题；
  右下角页码，不放页眉页脚，不用卡片、色块、大数字。

用法：
    python3 tools/build_deck_paper.py --out docs/汇报_2026-12-12_可规避性框架.pptx
"""
from __future__ import annotations

import argparse
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "runs", "figs")

INK = RGBColor(0x33, 0x3A, 0x42)
MUTED = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0x9A, 0xA1, 0xA9)
RED = RGBColor(0xC0, 0x00, 0x00)
RULE = RGBColor(0xC9, 0xCE, 0xD6)

FONT = "微软雅黑"
W, H = 13.333, 7.5
LM, RM = 0.72, 0.72
CW = W - LM - RM          # 11.89 in

TOTAL = 30


def fig(name):
    return os.path.join(FIGS, name + "_zh.png")


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(W)
        self.prs.slide_height = Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    # ---------------------------------------------------------------- 基础件
    def slide(self, title=None, kicker=None):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        if title:
            if kicker:
                box = s.shapes.add_textbox(Inches(LM), Inches(0.30),
                                           Inches(CW), Inches(0.28))
                tf = box.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                r = p.add_run()
                r.text = kicker
                r.font.size = Pt(11)
                r.font.color.rgb = MUTED
                r.font.name = FONT
            box = s.shapes.add_textbox(Inches(LM), Inches(0.54),
                                       Inches(CW), Inches(0.5))
            tf = box.text_frame
            tf.word_wrap = True
            tf.margin_left = 0
            tf.margin_top = 0
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = title
            r.font.size = Pt(21)
            r.font.bold = True
            r.font.color.rgb = INK
            r.font.name = FONT
            ln = s.shapes.add_connector(1, Inches(LM), Inches(1.02),
                                        Inches(LM + CW), Inches(1.02))
            ln.line.color.rgb = RULE
            ln.line.width = Pt(0.75)
        # 页码
        box = s.shapes.add_textbox(Inches(W - RM - 1.2), Inches(7.02),
                                   Inches(1.2), Inches(0.28))
        tf = box.text_frame
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT
        r = p.add_run()
        r.text = "%d / %d" % (self.n, TOTAL)
        r.font.size = Pt(9.5)
        r.font.color.rgb = LIGHT
        r.font.name = FONT
        return s

    # ---------------------------------------------------------------- 文本
    @staticmethod
    def text(s, left, top, width, height, items, size=14.5, spacing=1.40,
             after=7, align=PP_ALIGN.LEFT):
        """items: 字符串，或 [(text, bold, color), ...] 的富文本段落列表。"""
        box = s.shapes.add_textbox(Inches(left), Inches(top),
                                   Inches(width), Inches(height))
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        tf.margin_right = 0
        tf.margin_top = 0
        tf.margin_bottom = 0
        first = True
        for it in items:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.alignment = align
            p.line_spacing = spacing
            p.space_after = Pt(after)
            parts = it if isinstance(it, (list, tuple)) else [(it, False, INK)]
            for txt, bold, color in parts:
                r = p.add_run()
                r.text = txt
                r.font.size = Pt(size)
                r.font.bold = bold
                r.font.color.rgb = color
                r.font.name = FONT
        return box

    @staticmethod
    def formula(s, lines, top, size=16.5, width=None, left=None):
        width = width or CW
        left = LM if left is None else left
        box = s.shapes.add_textbox(Inches(left), Inches(top),
                                   Inches(width), Inches(0.42 * len(lines) + 0.1))
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        tf.margin_top = 0
        first = True
        for ln in lines:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.alignment = PP_ALIGN.CENTER
            p.line_spacing = 1.15
            p.space_after = Pt(6)
            r = p.add_run()
            r.text = ln
            r.font.size = Pt(size)
            r.font.name = "Cambria Math"
            r.font.color.rgb = INK
        return box

    # ---------------------------------------------------------------- 图
    @staticmethod
    def _cap_h(text):
        import math
        per_line = 46.0          # 10.5 pt 雅黑粗体在 11.89 in 内的稳妥行宽
        return 0.27 * max(1, math.ceil(len(text) / per_line))

    @staticmethod
    def picture(s, name, top, max_w=CW, max_h=3.75, caption=None, left=None):
        from PIL import Image
        path = fig(name)
        with Image.open(path) as im:
            pw, ph = im.size
        k = min(max_w / pw, max_h / ph)
        w, h = pw * k, ph * k
        if left is None:
            left = LM + (CW - w) / 2.0
        s.shapes.add_picture(path, Inches(left), Inches(top),
                             Inches(w), Inches(h))
        if not caption:
            return top + h
        cap_top = top + h + 0.06
        cap_h = Deck._cap_h(caption)
        Deck.caption(s, caption, cap_top)
        return cap_top + cap_h + 0.03

    @staticmethod
    def caption(s, text, top, left=None, width=None):
        left = LM if left is None else left
        width = CW if width is None else width
        box = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(Deck._cap_h(text)))
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = 0
        tf.margin_top = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = text
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = INK
        r.font.name = FONT

    # ---------------------------------------------------------------- 三线表
    @staticmethod
    def table(s, headers, rows, widths, top, size=11, row_h=0.32,
              head_h=0.34, note=None, first_left=True):
        total = sum(widths)
        widths = [w * CW / total for w in widths]
        nrow = len(rows) + 1
        height = head_h + row_h * len(rows)
        shape = s.shapes.add_table(nrow, len(headers), Inches(LM), Inches(top),
                                   Inches(CW), Inches(height))
        tbl = shape.table
        tbl.first_row = False
        tbl.horz_banding = False
        for j, w in enumerate(widths):
            tbl.columns[j].width = Inches(w)
        tbl.rows[0].height = Inches(head_h)
        for i in range(1, nrow):
            tbl.rows[i].height = Inches(row_h)

        def put(i, j, text, bold=False, color=INK, align=PP_ALIGN.CENTER):
            cell = tbl.cell(i, j)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = align
            r = p.add_run()
            r.text = text
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color
            r.font.name = FONT

        for j, h in enumerate(headers):
            put(0, j, h, bold=True)
        for i, row in enumerate(rows, 1):
            for j, v in enumerate(row):
                bold = v.startswith("**") and v.endswith("**")
                v2 = v.strip("*")
                put(i, j, v2, bold=bold,
                    align=PP_ALIGN.LEFT if (first_left and j == 0) else PP_ALIGN.CENTER)

        # 顶线、表头线、底线（画成细矩形，避免单元格边框的 XML 顺序问题）
        def line(y, w_pt, color=INK):
            h = Inches(0.012 if w_pt > 1 else 0.008)
            r = s.shapes.add_shape(1, Inches(LM), Inches(y), Inches(CW), h)
            r.fill.solid()
            r.fill.fore_color.rgb = color
            r.line.fill.background()
            r.shadow.inherit = False

        line(top, 1.6)
        line(top + head_h, 0.9)
        line(top + head_h + row_h * len(rows), 1.6)
        if note:
            Deck.text(s, LM, top + height + 0.06, CW, 0.3, [note],
                      size=10, spacing=1.2, after=0)
        return top + height


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        ROOT, "docs", "汇报_2026-12-12_可规避性框架.pptx"))
    a = ap.parse_args()

    d = Deck()
    S = d.slide

    # ------------------------------------------------------------ 1 封面
    s = S()
    Deck.text(s, LM, 1.85, CW, 1.5, [
        [("复杂交通场景下碰撞风险的", True, INK)],
        [("可规避性时空表征与避撞决策方法", True, INK)],
    ], size=30, spacing=1.25, after=4, align=PP_ALIGN.LEFT)
    Deck.text(s, LM, 3.55, CW, 0.45, [
        [("以动作条件机会约束为核心的风险判别框架", False, MUTED)]],
        size=15, after=0, align=PP_ALIGN.LEFT)
    ln = s.shapes.add_connector(1, Inches(LM), Inches(4.22),
                                Inches(LM + 4.2), Inches(4.22))
    ln.line.color.rgb = RULE
    ln.line.width = Pt(0.75)
    Deck.text(s, LM, 5.55, 6.0, 1.1, [
        [("汇报人：谢宇瀚", False, INK)],
        [("汇报时间：2026 年 12 月 12 日", False, INK)],
    ], size=13, after=4, align=PP_ALIGN.LEFT)

    # ------------------------------------------------------------ 2 框架
    s = S("汇报框架", kicker="全文五章，一条主线：把“风险有多大”换成“可证明安全到什么程度”")
    Deck.text(s, LM, 1.35, CW, 4.6, [
        [("第 1 章　绪论", True, INK),
         ("　　为什么要判定而不是打分：动作缺失、统计无保证、分辨率不足、模态外语义错位。", False, INK)],
        [("第 2 章　相关理论与技术", True, INK),
         ("　　摩擦圆与车辆能力、基于动作量的阶段划分、组合机动、两级可规避水平、完备性与分辨率、共形覆盖。", False, INK)],
        [("第 3 章　时空表征与避撞决策方法", True, INK),
         ("　　QTP 分位数预测、分裂共形校准、解析接触概率、动作条件求解、可达集模态外风险、时空表征、时序知识图谱。", False, INK)],
        [("第 4 章　实验与分析", True, INK),
         ("　　LevelX 四个数据集、1499 帧主结果、三重判别力证据、消融与知识图谱三臂配对。", False, INK)],
        [("第 5 章　总结与讨论", True, INK),
         ("　　贡献的实质、风险预算的角色、尚不能声称的结论。", False, INK)],
    ], size=15.5, spacing=1.50, after=14)
    Deck.text(s, LM, 6.15, CW, 0.5, [
        [("前期基础工作（摩擦圆、阶段划分、组合机动）并入第 2 章，"
          "它们是本文判据的物理起点。", False, RED)]], size=12, after=0)

    # ------------------------------------------------------------ 3 背景
    s = S("1.1　研究背景：风险值算出之后，凭什么相信它",
          kicker="第 1 章　绪论")
    Deck.text(s, LM, 1.30, CW, 4.4, [
        "道路交通事故的成因中，相当一部分可归因于驾驶人对前方态势的误判或反应滞后。"
        "自动驾驶把这一判断交给算法，随之而来的问题是如何用可计算的方式表达危险，"
        "并使该表达足以支撑制动、避让与最小风险策略的选择。",
        "既有做法沿两条线索展开：交通安全工程一侧以 TTC、PET、DRAC 等替代安全指标定义标量并设阈值；"
        "机器学习一侧随大规模轨迹数据集公开转向深度网络。两者在工程中被拼接成"
        "“预测轨迹—代入度量—按概率加权—输出风险值”的常见流程。",
        [("这一流程留下一个尚未闭合的环节：风险值算出之后，凭什么相信它。", True, RED)],
        "真实道路上的分布漂移是常态。同一个预测模型在不限速高速与城市无信号路口上的误差结构差别很大，"
        "在训练集上标定得当的分布参数，换一段道路往往已经系统性低估。"
        "本文因此把问题重新表述为一个可以判定真假的命题：在给定置信水平下，"
        "是否存在一个自车可执行的动作，使碰撞概率不超过该水平。",
    ], size=15.5, spacing=1.48, after=9)

    # ------------------------------------------------------------ 4 现状
    s = S("1.2–1.3　四条线索与四个缺口", kicker="第 1 章　绪论")
    Deck.table(s,
               ["方法类别", "风险量的形式", "与自车动作", "统计保证", "小概率可判定"],
               [["替代安全指标", "TTC / PET / DRAC 与阈值", "无", "无", "否"],
                ["风险场与势场", "空间标量场、代价地图", "无", "无", "否"],
                ["形式化安全与可达集", "不变集、HJ 可达性、安全距离", "显式", "最坏情况确定性", "非概率上界"],
                ["预测 + 共形", "分位数区间、覆盖区域", "显式", "有限样本覆盖", "可判定"]],
               widths=[2.5, 3.4, 1.9, 2.4, 2.0], top=1.35, size=11.5, row_h=0.42)
    Deck.text(s, LM, 3.75, CW, 2.9, [
        [("缺口一　风险量与动作无关。", True, RED),
         ("占据栅格、风险场与 TTC 族指标都是场景的时间或空间函数，"
          "同一时刻无论自车准备加速通过还是减速让行，数值相同，无法翻译为控制指令。", False, INK)],
        [("缺口二　不确定性的统计含义不明。", True, RED),
         ("似然训练得到的标准差是拟合优度，1.96 倍标准差只是名义区间，没有定理保证覆盖率。", False, INK)],
        [("缺口三　估计量分辨率不足。", True, RED),
         ("6 模态 × 每模态 4 条样本时，最小非零值 1/24 ≈ 0.042；判据要求 0.01 时，"
          "除全零之外一律不满足，四级判别退化为二值。", False, INK)],
        [("缺口四　模态外概率语义错位。", True, RED),
         ("环岛实测模态外概率可达 0.5，若全部算作碰撞，任何动作的可规避水平都被压在 0.5 以下。", False, INK)],
    ], size=15.5, spacing=1.48, after=8)

    # ------------------------------------------------------------ 5 本文工作
    s = S("1.4　本文工作：五个相互衔接的环节", kicker="第 1 章　绪论")
    Deck.text(s, LM, 1.30, CW, 4.9, [
        [("① 判据的物理起点是动作量。", True, RED),
         ("摩擦圆给出附着上限，车辆能力矩形给出制动与转向上限，两者之交为可行域；"
          "所需动作量落在日常水平内为预警，仍在可行域内为危险，超出为不可规避。概率问题由此还原为几何问题。", False, INK)],
        [("② 动作条件的机会约束语义。", True, RED),
         ("给定候选动作、多模态预测与风险预算，接触概率取各模态按模态概率加权再加模态外风险；"
          "动作集按舒适程度分两层并保持包含关系，两个可规避水平的大小关系由构造保证。", False, INK)],
        [("③ 解析接触概率。", True, RED),
         ("碰撞事件对应他车中心落入两个有向包围盒的 Minkowski 和，用轴对齐矩形保守外接后，"
          "单步概率即两个一维高斯区间概率之积，时域按相关时间切块取并集。分辨率下限、跨种子方差与采样计算量同时消除。", False, INK)],
        [("④ 带覆盖保证的预测区域。", True, RED),
         ("分位数回归给出条件分位函数，分裂共形把它转换为可交换性下具有有限样本覆盖的区域；"
          "共形半径刻画等值线位置而非散布尺度，二者相差 √(−2 ln α) = 2.448。", False, INK)],
        [("⑤ 可达集条件下的模态外风险。", True, RED),
         ("把模态外贡献写成“模态外概率 × 条件接触概率”，条件概率由最大熵假设与动力学可达半径给出，"
          "并复用同一套几何积分。四级判别由此恢复判别力（rounD 四相态齐现）。", False, INK)],
    ], size=14.5, spacing=1.46, after=10)

    # ------------------------------------------------------------ 6 判据要素
    s = S("2.1　场景、动作与机会约束判据", kicker="第 2 章　相关理论与技术")
    Deck.text(s, LM, 1.28, CW, 1.6, [
        "帧 t 的场景状态记为 S_t = (E, {A_i})，E 为主车，A_i 为参与者；"
        "动作 u 取自离散族 brake、steer、combo。给定多模态预测与模态外概率，"
        "自车执行 u 时的接触概率为：",
    ], size=13, spacing=1.3, after=4)
    Deck.formula(s, ["P_hit(u) = Σ_k π_k · h_k(u) + r_u(u),　r_u(u) ≤ p_u"], 2.62)
    Deck.text(s, LM, 3.30, CW, 1.0, [
        "h_k 为模态内条件接触概率，r_u 为模态外部分的贡献。对多个参与者按独立近似聚合："
        "P_scene = 1 − Π_i (1 − P_i)，乘积形式避免概率随车辆数线性膨胀。",
    ], size=13, spacing=1.3, after=4)
    Deck.formula(s, ["判据：P_hit(u) ≤ ε　（ε 为风险预算，默认 0.05）"], 4.35)
    Deck.text(s, LM, 5.00, CW, 1.7, [
        [("判据要求“存在一个动作满足预算”，而不是“当前动作满足预算”。", True, RED),
         ("这与模型预测控制中的联合机会约束同形，但语义略弱也更为实用："
          "不要求约束对轨迹所有时刻同时成立，而要求它在求得的接触概率意义下成立，"
          "而接触概率本身已对时域取并集，聚合了整条轨迹的信息。", False, INK)],
    ], size=15, spacing=1.48, after=6)

    # ------------------------------------------------------------ 7 摩擦圆
    s = S("2.2　摩擦圆与车辆能力边界", kicker="第 2 章　相关理论与技术　·　前期工作")
    Deck.text(s, LM, 1.24, CW, 1.55, [
        "轮胎与路面的合力有上限：F_x² + F_y² ≤ (μF_z)²，两边除以质量得加速度维度的约束 "
        "a_x² + a_y² ≤ (μ g)²。干燥路面 μ = 0.85 时半径 μ g = 8.34 m/s²。"
        "若纵向与横向附着系数不同，圆退化为椭圆；再与车辆能力矩形（纵向 8.0、横向 5.0 m/s²）取交，"
        "才得到真实可用的可行域。",
    ], size=15, spacing=1.48, after=4)
    y = Deck.picture(s, "fig_prior_friction", top=2.90, max_h=3.60,
                 caption="图 2-1　摩擦圆与车辆能力边界。(a) 摩擦圆；(b) 能力矩形截断圆，阴影为可行域；(c) 纵横异性时圆退化为椭圆")

    # ------------------------------------------------------------ 8 阶段划分
    s = S("2.3　基于动作量的阶段划分", kicker="第 2 章　相关理论与技术　·　前期工作")
    Deck.text(s, LM, 1.22, CW, 1.5, [
        "对每一种机动记所需动作量为 r_m，日常水平阈值 c_m，能力上限 b_m，定义 "
        "F^C_m = {r_m ≤ c_m}、F^B_m = {r_m ≤ b_m}，则三个阶段为 "
        "W = ∪F^C、C = (∪F^B) ∖ W、U = A ∖ ∪F^B。三集合互斥且穷尽，"
        "C 与 U 的分界即最后一次还能靠机动规避事故的时刻——最晚反应点。",
    ], size=15, spacing=1.46, after=4)
    y = Deck.picture(s, "fig_prior_phases", top=2.82, max_h=3.55,
                 caption="图 2-2　动作量平面上的三个区域与阶段轴：阈值 c 由日常减速能力决定，阈值 b 由当前纵向用量下的摩擦圆给出")
    Deck.text(s, LM, y + 0.04, CW, 0.6, [
        [("阶段名沿用“不可规避（Unavoidable）”，它表示在当前预测质量与动作能力下无法证明安全，"
          "与“一定相撞”是两个命题。", False, RED)]], size=11.5, spacing=1.2, after=0)

    # ------------------------------------------------------------ 9 组合机动
    s = S("2.4　组合机动的构造与校验", kicker="第 2 章　相关理论与技术　·　前期工作")
    Deck.text(s, LM, 1.22, 5.6, 3.4, [
        "组合机动是在反应时间 t_r 之后同时施加纵向 a_x 与横向 a_y。这里有一个方向相反的两难："
        "制动延长接触时间、降低横向需求，却也消耗纵向附着、减少横向可用量。",
        "在 [0, cap_brake] 上取若干档位，算接触时刻 T(a_x)；若 T = ∞ 纯制动已足够，取 a_y = 0，"
        "否则 a_y = 2W_clr / (T − t_r)²。",
        "校验落在摩擦圆内且低于横向上限：Φ = (a_x/μg)² + (a_y/μg)² ≤ 1，"
        "在可行候选中按 a_x + a_y 取最小者。",
    ], size=14.2, spacing=1.44, after=8)
    y = Deck.picture(s, "fig_prior_combo", top=1.38, max_w=6.15, max_h=3.45,
                 caption=None, left=6.55)
    Deck.caption(s, "图 2-3　制动档位—接触时刻—所需横向量，以及附着平面上的候选点",
                 4.98, left=6.55, width=6.15)
    Deck.text(s, LM, 5.62, CW, 1.3, [
        [("两个方向的用量都会消耗处置余量，所以取和而非取最大。", True, RED)],
        "示例（主车 13.9 m/s、前方 25 m 冲突点、横向净空 2.6 m、t_r = 0.7 s）："
        "制动超过约 4.2 m/s² 后已能停车，横向需求降为零，组合机动退化为纯制动；"
        "所需动作量超出摩擦圆时任何候选都不可行，这正是不可规避阶段的几何含义。",
    ], size=11.5, spacing=1.25, after=0)

    # ------------------------------------------------------------ 10 两级水平
    s = S("2.5　两级可规避水平与四级判别", kicker="第 2 章　相关理论与技术")
    Deck.formula(s, ["A_c = 1 − min_{u∈U_c} P_hit(u),　　A_e = 1 − min_{u∈U_e} P_hit(u)"], 1.20)
    Deck.text(s, LM, 1.85, CW, 1.5, [
        "两个标量不是面积、不是测度、也不是概率质量，其含义是该动作集合所能达到的最优安全水平。"
        "由于 U_c ⊆ U_e，最小值在更大的集合上取得，故 A_c ≤ A_e：严重程度因而可以沿一条线单调排列，"
        "无需逐场景调节阈值。",
    ], size=15.5, spacing=1.48, after=4)
    Deck.table(s,
               ["相态", "判据（ε 为风险预算，u₀ 为保持动作）", "对应措施"],
               [["安全 Safe", "P_hit(u₀) ≤ ε", "正常行驶"],
                ["预警 Warning", "A_c ≥ 1 − ε", "持续监测，准备减速，评估变道空间"],
                ["危险 Critical", "A_c < 1 − ε ≤ A_e", "紧急制动、变道避让，或两者组合"],
                ["不可规避 Unavoidable", "A_e < 1 − ε", "全力减速，减小相对速度与接触角"]],
               widths=[2.8, 4.6, 4.4], top=3.05, size=12.5, row_h=0.46,
               note="不可规避不等于必然碰撞：它表示在当前预测质量与动作能力下无法证明安全。")
    Deck.text(s, LM, 5.90, CW, 1.2, [
        [("级联次序即判据的优先权：", True, RED),
         ("先看保持动作是否已满足预算（安全），再看舒适集（预警）、紧急集（危险），"
          "最后才是不可规避。安全在原始定义下是预警的子集，必须用级联把二者分开。", False, INK)],
    ], size=14.5, spacing=1.45, after=0)

    # ------------------------------------------------------------ 11 完备性/分辨率
    s = S("2.6　完备性与估计量的分辨率下限", kicker="第 2 章　相关理论与技术")
    Deck.text(s, LM, 1.26, 5.45, 3.4, [
        [("命题 1（良定义性）", True, INK),
         ("按安全、预警、危险、不可规避的优先次序判定时，四个相态互斥且穷尽。"
          "安全在原始定义下是预警的子集，必须用级联把二者分开——四条判据实际上只有三条。", False, INK)],
        [("命题 2（分辨率下限）", True, INK),
         ("若各模态等概率，计数估计量的支撑是格距 1/(KS) 的等差数列；"
          "当 ε < 1/(KS) 时，判据与“估计值为零”完全等价。K = 6、S = 4 时格距 0.042，"
          "而知识图谱会把预算收紧到 0.01。", False, INK)],
        [("这正是早期版本在零碰撞的良性环岛上判出 10/12 帧不可规避的真实原因。", False, RED)],
    ], size=15.5, spacing=1.48, after=10)
    Deck.picture(s, "fig_extra_resolution", top=1.62, max_w=5.55, max_h=2.2,
                 caption=None, left=6.55)
    Deck.caption(s, "图 2-5　计数型估计量能报出的格点（左）与闭式积分、计数估计的对照（右）",
                 4.02, left=6.55, width=5.55)
    Deck.text(s, LM, 5.72, CW, 1.4, [
        "除分辨率之外还有方差：h_k ~ Bin(S, h_k)/S，S = 4、h_k = 0.5 时标准差 0.25，"
        "实测跨 5 个种子的接触概率标准差为 0.0245，已足以使分级不可复现。",
    ], size=11.5, spacing=1.25, after=0)

    # ------------------------------------------------------------ 12 共形
    s = S("2.7　共形预测的覆盖保证", kicker="第 2 章　相关理论与技术")
    Deck.text(s, LM, 1.26, CW, 1.2, [
        "分裂共形只需一个与训练集不重叠的校准集，即可把任意非一致性分数转换为有限样本的覆盖保证。"
        "设校准集为 {(x_i, y_i)}，分数取有限样本修正分位：",
    ], size=13, spacing=1.3, after=4)
    Deck.formula(s, ["q̂ = Quantile_{⌈(n+1)(1−α)⌉/n}({s_i})，　P(y ∈ ∪_k B(μ_k, q̂ σ_k)) ≥ 1 − α"], 2.05)
    Deck.text(s, LM, 2.75, CW, 2.1, [
        "该结论不依赖分布假设：既不要求误差服从高斯，也不要求模型正确，只要求可交换性。"
        "代价有两处：覆盖率只是下界，分布漂移下需要自适应版本；"
        "共形半径刻画的是等值线位置而非散布尺度。",
        [("把半径当标准差用，等价于把预测密度整体放大 2.448 倍——风险场随之饱和，可规避动作集被清空。", True, RED)],
    ], size=15, spacing=1.48, after=10)
    Deck.formula(s, ["σ′ = q̂ σ / √(−2 ln α)，　α = 0.05 时 √(−2 ln 0.05) = 2.448"], 4.95)
    Deck.text(s, LM, 5.55, CW, 1.2, [
        "换算关系的确立是本文把“预测区间”接到“接触概率积分”上的关键一步；"
        "缺了它，两件本来正确的东西拼在一起就是错的。",
    ], size=13, spacing=1.32, after=0)

    # ------------------------------------------------------------ 13 框架
    s = S("3.1–3.2　总体框架与接触几何", kicker="第 3 章　时空表征与避撞决策方法")
    y = Deck.picture(s, "fig_framework", top=1.22, max_h=3.95,
                 caption="图 3-1　六个阶段处理链路；知识图谱是判据的第二条通道：预算通道给出 ε_eff(t)，边界通道独立于预算否决“安全”")
    Deck.text(s, LM, 5.70, CW, 1.2, [
        "接触几何在第二阶段完成：他车预测中心按两车包络外接为 Minkowski 和，单步接触概率即两个一维高斯区间概率之积，"
        "外接是保守的，得到的因而是上界。相态则只由一个入口给出：第四阶段求解器。其余部件要么为它提供证据（预测、校准、图），"
        "要么为它提供约束（预算、边界）。这条“单一出口”的约定，是后面所有实验可复现的前提。",
    ], size=15.5, spacing=1.48, after=0)

    # ------------------------------------------------------------ 14 QTP
    s = S("3.3　分位数轨迹预测器 QTP", kicker="第 3 章　时空表征与避撞决策方法")
    Deck.text(s, LM, 1.24, CW, 1.6, [
        "预测器决定风险判据的可信度。主流做法以混合高斯的负对数似然训练，再把标准差乘 1.96 当作 95% 区间；"
        "但那个标准差是训练集上最可能的散布，统计含义是拟合优度，不是覆盖。"
        "本文改为直接回归条件分位数：对每个分位水平最小化 pinball 损失，不假设分布形态，"
        "区间宽度随场景难度与时域自适应伸缩。",
    ], size=14.5, spacing=1.46, after=4)
    y = Deck.picture(s, "fig_principle_qtp", top=2.55, max_h=3.55,
                 caption="图 3-2　因果空洞 TCN + 单层交叉注意力 + 可学习模态查询；残差以匀速外推为基准，输出逐模态逐时域步的条件分位数")
    Deck.text(s, LM, y + 0.04, CW, 0.6, [
        [("结构要点：一次前馈覆盖全部历史帧，避免逐步递归的误差累积；残差参数化把学习目标限定在“偏离匀速多少”。", False, RED)],
    ], size=11.5, spacing=1.2, after=0)

    # ------------------------------------------------------------ 15 共形校准
    s = S("3.4　分裂共形区域校准", kicker="第 3 章　时空表征与避撞决策方法")
    Deck.text(s, LM, 1.24, CW, 1.4, [
        "把分位数区间转换成具有覆盖保证的预测区域，只需三步：留出与训练集不重叠的校准集、"
        "按标准化残差取非一致性分数、取有限样本修正分位。代价是必须预留一个 recording，"
        "换来的是不依赖分布假设的覆盖率下界。",
    ], size=14.5, spacing=1.46, after=4)
    y = Deck.picture(s, "fig_principle_conformal", top=2.45, max_h=3.60,
                 caption="图 3-3　留出残差的经验分布、覆盖半径随时域的增长，以及校准前后的覆盖率对照")
    Deck.text(s, LM, y + 0.04, CW, 0.7, [
        "三项实现决断必须写清楚：残差用标准化尺度、分位取有限样本修正、半径换算为 σ′ 后再进入密度积分。",
    ], size=11.5, spacing=1.2, after=0)

    # ------------------------------------------------------------ 16 解析接触
    s = S("3.5　解析接触概率：把计数换成积分", kicker="第 3 章　时空表征与避撞决策方法")
    Deck.text(s, LM, 1.24, CW, 1.5, [
        "两车接触是一个几何事件，等价于他车中心落入两个有向包围盒的 Minkowski 和。"
        "在自车体系下用轴对齐矩形保守外接该区域，单步接触概率即两条一维高斯区间概率之积。"
        "外接是保守的，积出的概率因而是一个上界——对安全判据而言方向正确。",
    ], size=14.5, spacing=1.46, after=4)
    Deck.formula(s, ["h(x) = [Φ((x_hi − μ_x)/σ_x) − Φ((x_lo − μ_x)/σ_x)] · "
                     "[Φ((z_hi − μ_z)/σ_z) − Φ((z_lo − μ_z)/σ_z)]"], 2.80, size=15)
    Deck.text(s, LM, 3.45, CW, 1.5, [
        "时域上不能把单步概率直接做独立并集：相邻时刻的位置强相关，独立假设会把结果推到接近 1。"
        "按一阶 Gauss–Markov 过程的相关时间把时域切成若干块，块内取最大值、块间取并集，"
        "得到的才是整条轨迹的接触概率。",
    ], size=14.5, spacing=1.46, after=4)
    Deck.text(s, LM, 5.05, CW, 1.6, [
        [("这一替换同时消除三件事：分辨率下限、跨种子方差、采样计算量。", True, RED),
         ("实测跨 5 个种子的标准差由 0.0110 归零，平均接触概率由 0.175 回到 0.205；"
          "计算量从 |U|×J×K×S 次轨迹推演降到 |U|×J×K 次闭式求值。", False, INK)],
    ], size=14.5, spacing=1.46, after=0)

    # ------------------------------------------------------------ 17 动作条件语义
    s = S("3.6　动作条件语义与组合机动执行", kicker="第 3 章　时空表征与避撞决策方法")
    Deck.text(s, LM, 1.22, CW, 1.6, [
        "此前的做法是对每个模态单独求“是否存在可躲开它的动作”，有则记该模态成功，再把成功模态的概率相加。"
        "但不同模态的成功可以由不同动作实现，而现实里自车只能执行一个动作。"
        "按旧式，两个“世界”单独看都可规避，可规避概率被算成 1.0；正确值是 0.5。",
    ], size=14.5, spacing=1.46, after=4)
    y = Deck.picture(s, "fig_extra_action_conditioned", top=2.55, max_h=3.55,
                 caption="图 3-4　逐模态相加语义与动作条件语义的对照：前者在安全方向上给出不可接受的乐观偏差")
    Deck.text(s, LM, y + 0.04, CW, 0.6, [
        [("修正方式：固定同一个动作跨全部轨迹假设评估，再在动作集合上取最小。", False, RED)],
    ], size=11.5, spacing=1.2, after=0)

    # ------------------------------------------------------------ 18 模态外风险
    s = S("3.7　可达集条件下的模态外风险", kicker="第 3 章　时空表征与避撞决策方法")
    Deck.text(s, LM, 1.22, CW, 1.6, [
        "多模态预测器额外输出真值落在全部模态之外的概率 p_u。一种形式上合法但语义错误的处理是令未知部分的风险等于 p_u，"
        "理由是它给出保守上界；但模态外概率只说明对方去了预测之外的位置，而绝大多数这样的位置并不与自车相撞。",
    ], size=14.5, spacing=1.46, after=4)
    y = Deck.picture(s, "fig_principle_risk_sources", top=2.50, max_h=3.55,
                 caption="图 3-5　接触概率的三类来源：已知风险、校准风险与模态外风险")
    Deck.text(s, LM, y + 0.04, CW, 0.7, [
        "修正：r_u(u) = p_u · P(contact | miss)，条件概率由未命中位置的最大熵假设与动力学可达半径确定，"
        "并复用同一套几何积分——保持了上界性质，又让模态外风险随动作与场景变化。",
    ], size=11.5, spacing=1.22, after=0)

    # ------------------------------------------------------------ 19 时空表征
    s = S("3.8　时空风险表征：可规避动作集合的收缩", kicker="第 3 章　时空表征与避撞决策方法")
    Deck.text(s, LM, 1.22, CW, 1.35, [
        "动作级可规避性在时间上的直接证据，是候选动作集合随冲突发展的收缩。"
        "每一帧把动作按接触概率相对预算着色：绿为可证、红为超限，扇面的闭合边界就是该帧的可规避区域。",
    ], size=14.5, spacing=1.46, after=4)
    y = Deck.picture(s, "fig_avoidable_set_rounD", top=2.40, max_h=3.60,
                 caption="图 3-6　rounD 环岛（主车 531）三个时刻的候选动作扇面：预警 → 危险 → 不可规避，边界随冲突发展闭合")
    Deck.text(s, LM, y + 0.04, CW, 0.7, [
        "最晚反应点由“还剩多少动作量”给出，而不是由某个经验阈值给出：这是把二维场的信息转移到时间维的方式。",
    ], size=11.5, spacing=1.2, after=0)

    # ------------------------------------------------------------ 20 知识图谱
    s = S("3.9　时序知识图谱与风险预算自适应", kicker="第 3 章　时空表征与避撞决策方法")
    Deck.text(s, LM, 1.22, CW, 1.5, [
        "逐帧把场景转为知识图谱快照，对相邻快照做差分得到四族事件：拓扑与关系族在密集交通中本就频繁，属弱证据；"
        "遮挡提示对应真实的信息丢失，属中等证据；预测残差跳变说明预测确实失准，是最强证据。"
        "事件强度驱动有效预算收紧，冲突解除后回升。",
    ], size=14.5, spacing=1.46, after=4)
    y = Deck.picture(s, "fig_principle_kg", top=2.55, max_h=3.60,
                 caption="图 3-7　快照差分 → 带类型事件 → 预算收紧与回弹；边携带方向与车道 → 独立于预算否决“安全”")
    Deck.text(s, LM, y + 0.04, CW, 0.65, [
        [("关键在允许回弹：只减不增的实现几帧内就触及下界，知识图谱退化为与场景无关的倒计时。", False, RED)],
    ], size=11.5, spacing=1.2, after=0)

    # ------------------------------------------------------------ 21 决策与验证
    s = S("3.10　决策、可执行性验证与不变量", kicker="第 3 章　时空表征与避撞决策方法")
    Deck.text(s, LM, 1.26, CW, 4.9, [
        "判据只有两条必要条件，同时成立才判安全：动作条件的接触概率不超过预算，且图上不存在持续越界的边界边。"
        "边界问的是“现在全力制动还来不来得及”，它对相对速度敏感、对模态概率不敏感，"
        "与接触概率漏掉的并不是同一批帧。",
        [("相态与建议动作始终由求解器唯一的入口给出。", True, RED),
         ("知识图谱不产生相态，它只向求解器提供证据；在线校验器拒绝任何帧号大于当前帧的快照或事实，"
          "从机制上排除未来信息泄漏。", False, INK)],
        "四条不变量被写成回归测试：两个可规避水平的大小关系、舒适集与紧急集的包含关系、"
        "相态互斥与优先次序、预算的边界与回弹。解析估计量另有一条：跨种子零方差。",
        "这些不变量看起来琐碎，但它们正是“静默退化”的探测器——系统照常输出相态，只是相态不再携带信息，"
        "这类失效只能靠不变量发现。",
    ], size=14.5, spacing=1.48, after=12)

    # ------------------------------------------------------------ 22 数据
    s = S("4.1　数据集与实验协议", kicker="第 4 章　实验与分析")
    y = Deck.picture(s, "fig_principle_scenarios", top=1.20, max_h=3.55,
                 caption="图 4-1　LevelX 四个公开数据集：高速公路、城市交叉口、环岛、匝道汇入汇出，恰覆盖四类风险成因")
    Deck.text(s, LM, 5.05, CW, 2.0, [
        "数据划分按 recording 进行，训练与校准用 0 至 5，测试用留出的 6 与 7。不按窗口随机抽取："
        "相邻帧的轨迹几乎相同，随机划分会把同一段轨迹同时放进训练与测试。",
        "主实验取 12 个按峰值接触概率挑选的风险富集案例，每数据集 3 个、约 375 帧，共 1499 帧；"
        "消融与配对实验在同一批案例上按步长 2 抽取。",
    ], size=15.5, spacing=1.48, after=8)

    # ------------------------------------------------------------ 23 预测与共形
    s = S("4.2　轨迹预测与共形覆盖率", kicker="第 4 章　实验与分析")
    Deck.table(s,
               ["数据集", "QTP minADE", "CV", "CA", "QTP minFDE", "覆盖率", "3 s 分位"],
               [["inD", "**0.057**", "0.064", "0.090", "**0.132**", "1.000", "6.81"],
                ["rounD", "**0.941**", "2.280", "1.225", "**2.711**", "0.971", "9.41"],
                ["highD", "**0.144**", "0.250", "0.154", "**0.365**", "0.987", "1.86"],
                ["exiD", "**0.190**", "0.389", "0.190", "**0.490**", "0.997", "2.47"],
                ["边缘", "—", "—", "—", "—", "**0.990**", "—"]],
               widths=[1.5, 2.0, 1.3, 1.3, 2.0, 1.7, 1.7], top=1.30, size=11.5, row_h=0.38,
               note="单位：米；QTP 相对匀速基线平均降低 minADE 40.9%。覆盖率取 α = 0.05，校准 recording 0–5，测试 6–7。")
    Deck.text(s, LM, 4.05, CW, 2.5, [
        "改进集中在困难场景：高速直行上匀速外推已接近最优（0.25 m），环岛上线性外推会把车送进彼此（2.28 m），"
        "QTP 分别降到 0.144 m 与 0.94 m。基线已经很好的地方提升空间有限，基线失败的地方价值最大。",
        [("覆盖率高于名义值属正常现象，不应人为调低：", True, RED),
         ("共形给出的是下界，超覆盖意味着区间偏保守；把它调到恰好等于名义值需要额外假设，反而破坏保证。", False, INK)],
        "跨 recording 的覆盖率会掉到 0.80–0.86，前提是校准集只用一个 recording——这不是实现错误，"
        "recording 之间不可交换；校准池扩到四至六个后恢复到 0.95 以上。",
    ], size=15.5, spacing=1.48, after=9)

    # ------------------------------------------------------------ 24 主结果
    s = S("4.3　四个数据集上的主要结果：四级判别全部出现", kicker="第 4 章　实验与分析")
    Deck.table(s,
               ["数据集", "案例", "帧数", "平均 P_hit0", "中位 P_hit0", "平均 A_c", "平均 A_e",
                "安全 / 预警 / 危险 / 不可规避"],
               [["highD", "3", "375", "0.175", "0.008", "0.840", "0.845", "255 / 10 / 3 / 107"],
                ["exiD", "3", "374", "0.214", "0.013", "0.797", "0.799", "204 / 42 / 4 / 124"],
                ["inD", "3", "375", "0.149", "0.012", "0.929", "0.945", "238 / 57 / 12 / 68"],
                ["rounD", "3", "375", "0.284", "0.166", "0.781", "0.833", "77 / 60 / 52 / 186"],
                ["合计", "12", "**1499**", "—", "—", "—", "—", "**774 / 169 / 71 / 485**"]],
               widths=[1.2, 0.9, 1.0, 1.6, 1.6, 1.3, 1.3, 3.5], top=1.30, size=11, row_h=0.40,
               note="单一参数集；A_c、A_e 均不含保持动作。相态计数可由逐帧记录逐项对上：预警 = N(p>ε) − N(A_c)，危险 = N(A_c) − N(A_e)，不可规避 = N(A_e)。")
    Deck.text(s, LM, 4.15, CW, 2.45, [
        "四个数据集都出现了全部四个相态，判别力不是环岛独有的现象。接触概率的均值与中位数相差一到两个数量级，"
        "说明分布是重尾的：绝大多数帧接近零，少数冲突片段把均值拉高，相态正落在这条重尾上。",
        [("判为不可规避不等于撞车。", True, RED),
         ("它的含义是连紧急动作也证不出安全。这组案例按峰值风险挑选，不可规避相态占比因此明显高于自然车流；"
          "同一判据在未过滤的候选窗口中很少触发干预。", False, INK)],
    ], size=14.5, spacing=1.46, after=9)

    # ------------------------------------------------------------ 25 三重证据
    s = S("4.4　分级判别力的三重证据", kicker="第 4 章　实验与分析")
    Deck.text(s, LM, 1.22, CW, 1.5, [
        "判据是否有效，取决于它能否给出有区分度且随时间演化的标签。三个层面：相态构成、时间结构、风险预算敏感性。"
        "1499 帧中安全 774、预警 169、危险 71、不可规避 485，高速公路上 68% 为安全，环岛上只有 21%；"
        "相态在案例内部经历迁移并在冲突解除后回到安全。",
    ], size=14.5, spacing=1.46, after=4)
    y = Deck.picture(s, "fig_extra_eps_sensitivity", top=2.65, max_h=3.25,
                 caption="图 4-2　固定 1499 帧实测结果、只改风险预算重算相态：两端退化，中间区间四相态共存")
    Deck.text(s, LM, y + 0.04, CW, 0.9, [
        [("判别力并不依赖某个脆弱的临界点——", True, RED),
         ("0.02 至 0.08 内四相态共存。这也说明 2.6 节的分辨率为何关键：估计量若迫使预算只能取 0.05 以上，判别力被结构性锁死。", False, INK)],
    ], size=11.5, spacing=1.22, after=0)

    # ------------------------------------------------------------ 26 空间场
    s = S("4.5　空间场的口径：占据不等于风险", kicker="第 4 章　实验与分析")
    Deck.text(s, LM, 1.20, CW, 1.25, [
        "同一估计量、同一套共形协方差、同一个三秒时域，只改变自车的运动假设。第一列冻结自车，"
        "得到的是他人预测走廊的扫描包络；第二列保持当前速度，长条碎成有限的几块；第三列允许紧急动作，"
        "高值区收缩到真正躲不开的部分，边界闭合。",
    ], size=15.5, spacing=1.48, after=4)
    y = Deck.picture(s, "fig_field_threeway", top=2.45, max_h=3.55,
                 caption="图 4-3　三种自车假设下的空间风险场：静止自车（他人走廊）、不动作场、可规避场")
    Deck.text(s, LM, y + 0.04, CW, 0.85, [
        [("本文不主张用更精细的场绘制去“改善”长条，而是把可规避性放到时间维表达。", True, RED),
         ("二维场只承担两件事：为判据提供空间语境，让读者看清“占据”与“风险”的区别。", False, INK)],
    ], size=11.5, spacing=1.22, after=0)

    # ------------------------------------------------------------ 27 消融
    s = S("4.6　消融：六个组件服务于不同目标", kicker="第 4 章　实验与分析")
    Deck.table(s,
               ["变体", "相态熵", "平均 P_hit0", "平均 A_e", "跨种子 σ", "漏危", "误报", "F₁"],
               [["完整方法（含边界门控）", "0.767", "0.205", "0.856", "0.0000", "9.6%", "62.5%", "28.7"],
                ["去掉边界门控", "0.682", "0.205", "0.856", "0.0000", "**15.0%**", "**43.1%**", "**34.9**"],
                ["移除 QTP（改匀速）", "0.777", "0.283", "0.820", "0.0000", "1.6%", "66.8%", "29.5"],
                ["移除共形校准", "0.765", "0.179", "0.875", "0.0000", "8.6%", "58.6%", "30.4"],
                ["移除解析积分（改抽样）", "0.766", "0.175", "0.882", "**0.0110**", "25.1%", "61.3%", "24.8"],
                ["移除可达集模态外风险", "0.577", "**0.466**", "**0.563**", "0.0000", "9.1%", "75.5%", "25.2"]],
               widths=[3.4, 1.2, 1.6, 1.4, 1.5, 1.2, 1.2, 1.2], top=1.28, size=10.5, row_h=0.38,
               note="12 案例 × 125 帧，样本量 1499，车道感知标签，188 帧为真实近碰。")
    Deck.text(s, LM, 4.32, CW, 2.6, [
        "按组件分别读，用单一指标包装会得出错误结论：解析积分换来确定性与可复现性（跨种子 σ 由 0.0110 归零），"
        "但它同时把漏危率从 25.1% 降到 9.6%——抽样估计不只带来噪声，还会在概率本身引入系统偏差。",
        "可达集模态外风险换来正确的风险量级（平均 P 由 0.466 降到 0.205、A_e 由 0.563 升到 0.856）；"
        "QTP 换来精度，代价是把漏危“买”在系统性高估风险上；共形校准换来覆盖保证而非判别力。",
        [("边界门控是一次净损益的取舍：漏危 15.0% → 9.6%，误报 43.1% → 62.5%，F₁ 34.9 → 28.7。", True, RED)],
    ], size=13, spacing=1.32, after=8)

    # ------------------------------------------------------------ 28 三臂
    s = S("4.7　时序知识图谱的三臂配对实验", kicker="第 4 章　实验与分析")
    Deck.table(s,
               ["判据配置", "安全/预警/危险/不可规避", "漏危", "误报", "精度", "F₁", "ε 中位"],
               [["移除知识图谱", "775 / 166 / 69 / 490", "15.4%", "43.1%", "21.9%", "34.8", "0.0500"],
                ["仅事件族与预算", "729 / 160 / 89 / 522", "12.2%", "46.2%", "21.4%", "34.4", "0.0358"],
                ["**完整框架**", "487 / 401 / 90 / 522", "**9.0%**", "64.2%", "16.9%", "28.5", "0.0361"]],
               widths=[2.4, 3.4, 1.2, 1.2, 1.2, 1.0, 1.3], top=1.28, size=11, row_h=0.40,
               note="同一 1500 帧、车道感知标签、188 帧真实近碰；三个臂逐帧配对，缺帧不插值。")
    Deck.text(s, LM, 3.30, CW, 3.3, [
        "只调预算移不动判别力：仅加事件族与预算相对移除知识图谱几乎是中性的（漏危 15.4% → 12.2%，F₁ 34.8 → 34.4），"
        "因为预算只改阈值，不改判据的分辨能力。",
        [("真正把漏危压到个位数的是边界通道，代价是误报上升超过 20 个百分点。", True, RED),
         ("完整框架漏危 9.0%、提前预警率 96.3% → 100%、事件起点召回 50% → 75%；"
          "但精度 16.9%、F₁ 28.5，单看 F₁ 是三个臂里最差的一个。", False, INK)],
        "四个数据集没有一个“全面占优”：highD 三案例零真实近碰，边界通道只贡献误报；"
        "这一取舍是否值得取决于下游代价——误报只是多一次减速提醒尚可接受，若会触发强制接管，当前配置过于激进。",
    ], size=14.5, spacing=1.46, after=10)

    # ------------------------------------------------------------ 29 结论
    s = S("5　结论与后续工作", kicker="第 5 章　总结与讨论")
    Deck.text(s, LM, 1.28, CW, 5.0, [
        [("一处替换：", True, RED),
         ("把“风险有多大”换成“可证明安全到什么程度”，并把这个替换涉及的每个环节补成可验证的构造——"
          "估计量与判据匹配、语义正确性与统计有效性分离、退化的自我检测、判据的必要条件数目。", False, INK)],
        "在 LevelX 四个数据集上以单一参数集运行，覆盖四类形态：预测精度相对匀速基线平均改善 40.9%，"
        "共形覆盖率 0.990，解析估计量把跨种子方差归零，可达集模态外风险把平均接触概率由 0.466 压到 0.205，"
        "12 个案例的 1499 帧四相态齐现且与逐帧判据逐项对得上。",
        [("三类不能声称的事：", True, RED),
         ("共形校准以保守性换覆盖保证，不提升判别力；评测协议尚未定型，当前判别力证据是内部一致性；"
          "边界通道是一次用误报换召回的净损益，不能声称全指标占优，更不能替代接触概率判据。", False, INK)],
        "后续优先项：建立事件级评测协议并以首次接触时刻为锚衡量前置时间与虚警率；完成四数据集上的长序列闭环验证；"
        "动作集合由离散族扩展为连续优化；让知识图谱的后验校正在长序列上产生可检验的贡献。",
    ], size=15, spacing=1.50, after=13)

    # ------------------------------------------------------------ 30 致谢
    s = S()
    Deck.text(s, LM, 2.55, CW, 1.4, [
        [("感谢各位老师的倾听", True, INK)],
    ], size=28, after=10, align=PP_ALIGN.LEFT)
    Deck.text(s, LM, 3.55, CW, 0.6, [
        [("恳请批评指正", False, MUTED)]], size=15, after=0, align=PP_ALIGN.LEFT)
    ln = s.shapes.add_connector(1, Inches(LM), Inches(4.05),
                                Inches(LM + 4.2), Inches(4.05))
    ln.line.color.rgb = RULE
    ln.line.width = Pt(0.75)
    Deck.text(s, LM, 5.55, 6.0, 1.1, [
        [("汇报人：谢宇瀚", False, INK)],
        [("汇报时间：2026 年 12 月 12 日", False, INK)],
    ], size=13, after=4, align=PP_ALIGN.LEFT)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d.prs.save(a.out)
    print("→", a.out, "共 %d 页" % len(d.prs.slides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
