#!/usr/bin/env python
"""重构汇报 PPT：逻辑顺序、节号、相关工作表、公式旁的说明、主结果表。

做四件事，全部可重跑：

1. **重排方法一节**。原顺序在"判据 → 四级 → 分辨率 → 框架 → 预测 → 校准 → 积分"
   之间跳跃：先讲了框架，又退回讲估计量分辨率，再讲预测。新顺序按
   "判据 → 分级 → 框架总览 → 预测 → 校准 → 为什么必须解析 → 解析 → 风险构成
   → 动作语义 → 知识图谱" 走，每一节只回答上一节留下的缺口，编号 3.1–3.11 连续。
2. **两张相关工作表换成新的**：列名收敛到能直接读出缺口的维度，补上扩散/流匹配
   这一类，并在表下各加一句"所以本文要做什么"。
3. **公式旁的说明**：第 7 页三行公式原先没有任何标注，读者不知道哪一行是定义、
   哪一行是聚合、哪一行是判据。左侧各加一条小注。
4. **主结果表换成 1499 帧**：30 帧那张表在两个数据集上全是安全，与正文的
   774/169/71/485 自相矛盾。

用法：
    python tools/rebuild_ppt.py --deck docs/汇报_2026-12-12_可规避性框架_fixed.pptx \
        --out docs/汇报_2026-12-12_可规避性框架.pptx --apply
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

INK = RGBColor(0x33, 0x3A, 0x42)
MUTED = RGBColor(0x6B, 0x72, 0x80)
RED = RGBColor(0xC0, 0x00, 0x00)

# 重排后的页序（1 基，指原文件中的页号）
ORDER = [1, 2, 3, 4, 5, 6,          # 封面 / 背景 / 现状
         7, 8, 10,                  # 判据 → 四级 → 框架
         11, 12, 13,                # 预测动机 → 结构 → 校准
         9, 14,                     # 分辨率 → 解析积分
         15, 16, 17,                # 风险构成 → 动作语义 → 知识图谱
         18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]

# 原页号 → 新标题
TITLES = {
    7: "3.1 机会约束判据",
    8: "3.2 四级相态判别",
    10: "3.3 总体框架",
    11: "3.4 为什么用分位数回归",
    12: "3.5 QTP 的结构",
    13: "3.6 分裂共形校准",
    9: "3.7 估计量的分辨率",
    14: "3.8 解析接触积分",
    15: "3.9 风险的三类构成",
    16: "3.10 动作条件语义",
    17: "3.11 时序知识图谱",
}


# --------------------------------------------------------------- 小工具
def clear_and_set(shape, text):
    """保留第一个 run 的字符格式，替换整段文字。"""
    tf = shape.text_frame
    p = tf.paragraphs[0]
    for extra in list(tf.paragraphs[1:]):
        extra._p.getparent().remove(extra._p)
    runs = p.runs
    if not runs:
        r = p.add_run()
        r.text = text
        return r
    runs[0].text = text
    for r in list(runs[1:]):
        r._r.getparent().remove(r._r)
    return runs[0]


def add_para(shape, text, size=17.0, color=INK, bold=False, indent=None,
             space_before=0):
    tf = shape.text_frame
    p = tf.add_paragraph()
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    if indent is not None:
        tf.paragraphs[-1].paragraph_format.first_line_indent = Inches(indent)
    p.space_before = Pt(space_before)
    return p


def rich(shape, parts):
    """用 [(文字, 是否红, 是否粗)] 重写一段。"""
    tf = shape.text_frame
    for extra in list(tf.paragraphs[1:]):
        extra._p.getparent().remove(extra._p)
    p = tf.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    for text, red, bold in parts:
        r = p.add_run()
        r.text = text
        r.font.size = Pt(18.0)
        r.font.color.rgb = RED if red else INK
        r.font.bold = bold
    return p


def new_textbox(slide, x, y, w, h, text, size=12.0, color=MUTED,
                align=PP_ALIGN.LEFT, bold=False, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    r.font.italic = italic
    return tb


def set_title(slide, text, rule_w=None):
    head = None
    line = None
    for sh in slide.shapes:
        if sh.has_text_frame and sh.shape_id == 5:
            head = sh
        if sh.shape_type is not None and str(sh.shape_type).startswith("LINE"):
            line = sh
    if head is None:
        raise RuntimeError("找不到标题框")
    clear_and_set(head, text)
    n = len(text)
    head.width = Inches(min(12.6, 0.30 * n + 0.5))
    if line is not None:
        line.width = Inches(min(4.6, 0.30 * n))


def table_fill(table, rows, bold_last=True):
    """保持首行和首列的格式，按 rows 重写整张表。"""
    tbl = table._tbl
    trs = list(tbl.tr_lst)
    proto = copy.deepcopy(trs[1])          # 以第一行为正文样板
    while len(tbl.tr_lst) > 1:
        tbl.remove(tbl.tr_lst[-1])
    for _ in range(len(rows) - 1):
        tbl.append(copy.deepcopy(proto))
    for r, vals in zip(table.rows, rows):
        for c, val in zip(r.cells, vals):
            tf = c.text_frame
            for extra in list(tf.paragraphs[1:]):
                extra._p.getparent().remove(extra._p)
            p = tf.paragraphs[0]
            if p.runs:
                p.runs[0].text = val
                for extra in list(p.runs[1:]):
                    extra._r.getparent().remove(extra._r)
            else:
                p.add_run().text = val
    if bold_last:
        for c in table.rows[len(table.rows) - 1].cells:
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.bold = True


def find(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    raise RuntimeError("slide 中找不到 id=%d" % sid)


def find_name(slide, name):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    raise RuntimeError("slide 中找不到 %s" % name)



def _border(cell, edge, pt, color="404040"):
    from pptx.oxml.ns import qn
    from lxml import etree
    tcPr = cell._tc.get_or_add_tcPr()
    tag = {"L": "a:lnL", "R": "a:lnR", "T": "a:lnT", "B": "a:lnB"}[edge]
    for old in tcPr.findall(qn(tag)):
        tcPr.remove(old)
    ln = etree.SubElement(tcPr, qn(tag))
    ln.set("w", str(int(pt * 12700)))
    ln.set("cap", "flat")
    ln.set("cmpd", "sng")
    ln.set("algn", "ctr")
    fill = etree.SubElement(ln, qn("a:solidFill"))
    clr = etree.SubElement(fill, qn("a:srgbClr"))
    clr.set("val", color)
    dash = etree.SubElement(ln, qn("a:prstDash"))
    dash.set("val", "solid")
    # 边框必须排在填充之前
    tcPr.remove(ln)
    tcPr.insert(0, ln)


def three_line_table(slide, x, y, w, rows, col_w, row_h=0.50, head_h=0.46,
                     size=14.0):
    """三线表：表顶、表头下各一条线，表底一条粗线。"""
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w),
                                Inches(head_h + row_h * (nr - 1)))
    tb = gf.table
    tb.first_row = False
    tb.horz_banding = False
    for i, cw in enumerate(col_w):
        tb.columns[i].width = Inches(cw)
    for i, r in enumerate(tb.rows):
        r.height = Inches(head_h if i == 0 else row_h)
    for i, vals in enumerate(rows):
        for j, val in enumerate(vals):
            cell = tb.cell(i, j)
            cell.fill.background()
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.vertical_anchor = 3  # middle
            tf = cell.text_frame
            tf.word_wrap = False
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.size = Pt(size)
            r.font.bold = (i == 0)
            r.font.color.rgb = INK
    # 单元格边框在幻灯片渲染里会在列边界处断开，三条横线改用直线形状画
    from pptx.enum.shapes import MSO_CONNECTOR
    tot = head_h + row_h * (nr - 1)
    for dy, pt in ((0.0, 1.2), (head_h, 0.7), (tot, 1.2)):
        ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x),
                                        Inches(y + dy), Inches(x + w),
                                        Inches(y + dy))
        ln.line.width = Pt(pt)
        ln.line.color.rgb = RGBColor(0x40, 0x40, 0x40)
    return gf

# --------------------------------------------------------------- 各页
def do_slide5(s):
    set_title(s, "2 研究现状与本文工作", rule_w=3.1)
    rich(find(s, 15), [
        ("       把既有方法按四个维度排开：风险量是否以自车动作为条件、不确定性有没有"
         "统计保证、小概率区间能否判定、以及判据给出的动作是否可执行。", False, False),
        ("横着读这张表，没有一行同时通过这四道检验", True, False),
        ("——而这四者不是并列的：没有动作条件，概率落不到具体控制量上；没有覆盖保证，"
         "阈值只是名义数字；没有可判定性，小概率区间根本估不出来。", False, False),
    ])
    table_fill(find(s, 17).table, [
        ["研究类别", "代表性工作", "与自车动作的关系", "不确定性的统计保证", "小概率区间可判定性"],
        ["替代安全指标", "TTC、PET、DRAC", "无", "无", "无概率语义"],
        ["端到端风险预测", "RiskNet、DDRAM", "无", "无", "不可判定"],
        ["驾驶风险场", "DRIFT", "间接", "仅模态概率", "不可判定"],
        ["集合化预测与可达性", "SPOT、ICS、HJ 可达性", "有", "依赖动力学与感知假设", "可判定，保守度难控"],
        ["规则化安全", "RSS", "无", "确定性约束", "无概率语义"],
        ["共形预测与运动规划", "共形 MPC、自适应共形", "有", "有限样本覆盖", "可判定"],
        ["本文方法", "动作条件机会约束", "有", "有限样本覆盖", "可判定"],
    ])
    new_textbox(s, 0.50, 6.32, 12.4, 0.7,
                "后两列最难同时满足：覆盖保证要求误差分布可被样本检验，可判定性要求估计量"
                "在 ε 的量级上仍能连续取值——而计数型估计在 1/(模态数×样本数) 处就报不出数了。"
                "这条线索直接决定第三章为什么必须做解析积分。",
                size=15.0, color=INK)


def do_slide6(s):
    set_title(s, "2 研究现状与本文工作", rule_w=3.1)
    find(s, 7).top = Inches(1.84)
    new_textbox(s, 0.50, 0.92, 12.4, 0.95,
                "       轨迹预测是风险判据的上游，但它给出的“不确定性”能否当作概率使用，"
                "是另一回事。下表按多模态表达与参数化方式排列主流方法：它们的参数几乎都来自"
                "似然最大化，回答的是“训练集上最可能的散布”，而不是“真值落进区域的频率”。",
                size=16.0, color=INK)
    table_fill(find(s, 4).table, [
        ["代表方法", "发表年份", "多模态表达", "不确定性参数化方式", "参数是否具备覆盖语义"],
        ["Social LSTM", "2016", "单模态", "无显式参数", "否"],
        ["Social GAN", "2018", "采样", "生成器隐式", "否"],
        ["MultiPath", "2019", "锚点轨迹", "每模态高斯，负对数似然", "否"],
        ["Trajectron++", "2020", "潜变量加模态", "高斯混合，负对数似然", "否"],
        ["TNT、DenseTNT", "2021", "目标点加轨迹", "分类与回归联合似然", "否"],
        ["mmTransformer", "2021", "查询集合", "模态分类", "否"],
        ["MTR", "2022", "查询集合", "每查询高斯", "否"],
        ["MTP-GO", "2023", "高斯混合", "混合密度网络", "否"],
        ["QCNet", "2023", "查询集合", "模态分类与回归", "否"],
        ["扩散、流匹配类", "2024—", "生成采样", "生成过程隐式，需采样", "否"],
        ["本文 QTP", "—", "模态查询", "分位数回归＋共形", "是"],
    ])
    t = find(s, 4)
    t.top = Inches(2.16)
    for r in t.table.rows:
        r.height = Inches(0.33)
    new_textbox(s, 0.50, 6.60, 12.4, 0.62,
                "十行里没有一行的参数带覆盖语义：换一个数据集，阈值就得重新标定。本文把不确定性"
                "拆成两段——分位数回归给骨架，共形校准给覆盖率，后者才让 ε 有可检验的含义。",
                size=15.0, color=INK)


def do_slide7(s):
    set_title(s, "3.1 机会约束判据")
    # 三行公式左侧各加一条小注
    notes = [
        ("Picture 15", "① 逐模态加权，加模态外残差"),
        ("Picture 17", "② 场景级：至少撞上一辆"),
        ("Picture 18", "③ 机会约束：风险上界 ≤ 预算"),
    ]
    tops = {"Picture 15": 2.55, "Picture 17": 3.50, "Picture 18": 4.45}
    for sid, text in notes:
        sh = find_name(s, sid)
        sh.top = Inches(tops[sid])
        cy = (sh.top + sh.height / 2) / 914400.0
        new_textbox(s, 0.60, cy - 0.17, 3.45, 0.34, text, size=12.5,
                    color=MUTED, align=PP_ALIGN.RIGHT)


def do_slide10(s, fig_path):
    set_title(s, "3.3 总体框架")
    old = [sh for sh in s.shapes if sh.shape_type == 13][0]
    old._element.getparent().remove(old._element)
    lead = find(s, 19)
    lead.top = Inches(0.95)
    lead.height = Inches(1.10)
    rich(lead, [
        ("       左侧五个阶段是方法的主体，第六阶段把控制量写回状态，形成闭环。右侧只多一条"
         "支路：时序知识图谱不出相态，只改风险预算 ε。", False, False),
        ("六段串起来只做一件事：把“有没有风险”变成“有没有动作能躲开”", True, False),
        ("——预测给分布，校准给覆盖率，求解给两个可保证水平。", False, False),
    ])
    for r in lead.text_frame.paragraphs[0].runs:
        r.font.size = Pt(16.0)
    old_cap = find(s, 17)
    old_cap._element.getparent().remove(old_cap._element)
    pic = s.shapes.add_picture(fig_path, Inches(0.55), Inches(2.12),
                               width=Inches(12.25))
    # 等比缩放后居中
    pic.left = int((13.333 - 12.25) / 2 * 914400)
    new_textbox(s, 0.50, 5.58, 12.4, 0.34,
                "总体框架：六个阶段构成闭环；底部虚线框为知识图谱支路，只输出 ε_eff(t)，不输出相态；"
                "细节见 3.5、3.6、3.8、3.11 各节",
                size=14.0, color=INK, bold=True, align=PP_ALIGN.CENTER)
    new_textbox(s, 0.50, 6.10, 12.4, 0.95,
                "读这张图只需认准一件事：相态只有一个出口——第四阶段的求解器。知识图谱再强、"
                "预测再准，也只能改变预算与分布，不能直接给帧贴标签。这条约束避免了同一帧出现"
                "两个互相矛盾的相态，也是后文所有实验都能逐帧复核的前提。",
                size=15.5, color=INK)


def do_slide11(s):
    set_title(s, "3.4 为什么用分位数回归")
    rich(find(s, 19), [
        ("       预测器直接决定风险判据的可信度。主流做法是以混合高斯模型的最小化负对数似然"
         "训练，再把拟合出的标准差乘 1.96 当作“95% 置信区域”，", False, False),
        ("但标准差是训练集上的最大似然解，刻画的是训练分布下最可能的散布，"
         "并不能保证真值以 95% 的频率落进去", True, False),
        ("。前者是拟合参数，后者是频率承诺，两者之间没有推理关系。", False, False),
    ])
    three_line_table(s, 1.30, 2.55, 10.70, [
        ["", "高斯似然（现有做法）", "分位数回归（本文）"],
        ["训练目标", "最小化负对数似然", "最小化 pinball 损失"],
        ["参数是什么", "均值与标准差，对分布的拟合", "条件分位，区间边界本身"],
        ["给出的对象", "分布假设下的散布范围", "不依赖分布形态的区间边界"],
    ], [2.60, 4.05, 4.05], row_h=0.52, head_h=0.46, size=14.0)
    find_name(s, "图片 1").top = Inches(4.64)
    find(s, 7).top = Inches(5.20)
    new_textbox(s, 0.60, 6.55, 12.2, 0.6,
                "τ 取 0.05 与 0.95 即得中心 90% 区间；共形校准再做一次半径换算，"
                "而不是把分位差直接当标准差用。", size=13.5, color=MUTED)
    rich(find(s, 7), [
        ("对每个分位水平分别最小化，τ 取低分位与高分位即得中心区间的上下界。"
         "损失对分布形态不作假设，区间宽度随场景难度与时域自适应伸缩——", False, False),
        ("这是下一节共形校准的输入，而不是终点", True, False),
    ])


def do_slide13(s):
    set_title(s, "3.6 分裂共形校准", rule_w=2.9)
    rich(find(s, 19), [
        ("       分裂共形用一个与训练集不重叠的校准集，把分位数区间转换为具有", False, False),
        ("有限样本覆盖保证", True, False),
        ("的预测区域。它不要求预测误差服从高斯，也不要求模型正确，只要求校准样本与"
         "测试样本可交换；四个数据集留出 recording 上的边缘覆盖率为 0.990。", False, False),
    ])
    find_name(s, "Picture 19").top = Inches(3.02)
    add_para(find(s, 19),
             "       共形给出的是等值线的位置，不是散布尺度，两者差一个与置信水平有关的因子。"
             "忽略它会让预测密度整体放大 2.45 倍，风险场饱和、安全边界被无限放大，"
             "最终没有任何动作被判定为安全。", size=16.0, space_before=6)



def do_slide9(s):
    set_title(s, "3.7 估计量的分辨率")


def do_slide14(s):
    set_title(s, "3.8 解析接触积分", rule_w=3.0)


def do_slide15(s):
    set_title(s, "3.9 风险的三类构成", rule_w=3.0)


def do_slide16(s):
    set_title(s, "3.10 动作条件语义", rule_w=3.1)


def do_slide17(s):
    set_title(s, "3.11 时序知识图谱", rule_w=3.2)


def do_slide12(s):
    set_title(s, "3.5 QTP 的结构", rule_w=2.6)


def do_slide8(s):
    set_title(s, "3.2 四级相态判别", rule_w=2.9)


def do_slide23(s):
    set_title(s, "4.5 四个数据集上的主结果", rule_w=4.4)
    rich(find(s, 15), [
        ("       同一套参数跑完四类形态迥异的场景。12 个风险富集案例、1499 帧，", False, False),
        ("四个数据集上都出现了全部四个相态", True, False),
        ("——只取 30 帧时高速与匝道确实全是安全，那样的表说明不了分级有没有用；"
         "把案例补全之后，同一判据在四类几何上都给出了非退化的分布。", False, False),
    ])
    cap = find(s, 16)
    cap.top = Inches(2.62)
    clear_and_set(cap,
                  "四数据集主结果（12 个案例、1499 帧，单一参数集；括号内为中位数；"
                  "Ac、Ae 均不含保持动作）")
    old_t = find(s, 17)
    old_t._element.getparent().remove(old_t._element)
    three_line_table(s, 0.62, 3.02, 12.10, [
        ["数据集", "案例 / 帧数", "平均 P_hit0（中位）", "平均 Ac", "平均 Ae",
         "相态分布（安全 / 预警 / 危险 / 发生）"],
        ["highD", "3 / 375", "0.175（0.008）", "0.840", "0.845", "255 / 10 / 3 / 107"],
        ["exiD", "3 / 374", "0.214（0.013）", "0.797", "0.799", "204 / 42 / 4 / 124"],
        ["inD", "3 / 375", "0.149（0.012）", "0.929", "0.945", "238 / 57 / 12 / 68"],
        ["rounD", "3 / 375", "0.284（0.166）", "0.781", "0.833", "77 / 60 / 52 / 186"],
        ["合计", "12 / 1499", "—", "—", "—", "774 / 169 / 71 / 485"],
    ], [1.45, 1.75, 2.55, 1.35, 1.35, 3.65], row_h=0.40, head_h=0.55, size=13.5)
    bp = find(s, 18)
    bp.top = Inches(5.82)
    rich(bp, [
        ("       相态计数不是估出来的，可以与判据逐项对上：预警 = N(p>ε) − N(A_c)、"
         "危险 = N(A_c) − N(A_e)、发生 = N(A_e)。", False, False),
        ("highD、inD、rounD 三个数据集逐帧相符", True, False),
        ("，exiD 有 4 帧因保持动作恰好满足预算而差一格，已单独核过。"
         "另需注意均值与中位数差一个量级——风险是重尾的，绝大多数帧很安全，"
         "少数帧很危险，决定相态分布的正是这些少数帧。", False, False),
    ])
    for r in bp.text_frame.paragraphs[0].runs:
        r.font.size = Pt(16.0)


def do_slide26(s):
    set_title(s, "4.8 三类几何下的风险形态", rule_w=3.7)


def do_slide27(s):
    set_title(s, "4.9 消融实验", rule_w=2.2)


def do_slide25(s):
    rich(find(s, 19), [
        ("       12 个案例共 1499 帧中，安全 774、预警 169、危险 71、发生 485，四个相态全部"
         "出现，且分布随场景类型系统性变化——高速公路上 68% 为安全，环岛上只有 21%。"
         "案例内部普遍经历由安全向预警、危险、发生的迁移，", False, False),
        ("并在冲突解除后回到安全", True, False),
        ("。这种可逆性是判据有意义的前提，一个只会单向恶化的判据本质上仍是倒计时。", False, False),
    ])
    add_para(find(s, 19),
             "       固定实测帧的接触概率、只改风险预算重新判相态，可以回答“判别力是不是靠调 ε "
             "调出来的”：ε 趋近于零时全部判为发生，取 0.2 时大半判为安全，两端都退化；"
             "而在 0.02 至 0.08 的合理区间内四相态共存，说明判别力不依赖某个脆弱的临界点。",
             size=17.0)


# --------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fig", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "runs", "figs", "fig_framework_slide_zh.png"))
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    prs = Presentation(a.deck)

    # 1. 重排
    sld = prs.slides._sldIdLst
    items = list(sld)
    for it in items:
        sld.remove(it)
    for i in ORDER:
        sld.append(items[i - 1])

    S = prs.slides
    # 原页号 → 重排后的对象
    newpos = {orig: k for k, orig in enumerate(ORDER)}

    do_slide5(S[newpos[5]])
    do_slide6(S[newpos[6]])
    do_slide7(S[newpos[7]])
    do_slide8(S[newpos[8]])
    do_slide9(S[newpos[9]])
    do_slide10(S[newpos[10]], a.fig)
    do_slide11(S[newpos[11]])
    do_slide12(S[newpos[12]])
    do_slide13(S[newpos[13]])
    do_slide14(S[newpos[14]])
    do_slide15(S[newpos[15]])
    do_slide16(S[newpos[16]])
    do_slide17(S[newpos[17]])
    do_slide23(S[newpos[23]])
    do_slide25(S[newpos[25]])
    do_slide26(S[newpos[26]])
    do_slide27(S[newpos[27]])

    out = a.out or a.deck.replace(".pptx", "_new.pptx")
    prs.save(out)
    print("→", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
