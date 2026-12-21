#!/usr/bin/env python
"""把 PPT 里的公式图片统一重排：同一字号、同一 DPI、同一基线高度。

现状是七张公式图分别由不同来源生成，字号差三倍（slide 11 的字高约是
slide 7 的三倍），高度从 0.279 in 到 0.569 in 不等，摆在一起像拼贴。
这里用 matplotlib mathtext（STIX 字体，与 Times 正文同族）按统一字号重画，
按"图幅英寸 = 真实字号"换算，保证每一行公式在幻灯片上的字高一致。

用法：
    python tools/fix_ppt_formulas.py --deck docs/汇报_2026-12-12_可规避性框架.pptx
先出图看效果再加 --apply 写回。
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({
    "mathtext.fontset": "stix",
    "font.family": "STIXGeneral",
    "mathtext.default": "regular",
})

# 统一字号与安全边距（英寸）
FS = 21          # 公式字号，pt
PAD = 0.06       # mathtext 自带一点内边距，这里再加一点，避免数字贴边
MAX_W = 8.5      # 单张图最大显示宽度，超过则整体缩放

# (slide, shape_id, tex, 说明)
FORMULAS = [
    (7, 16,
     r"$P_{\mathrm{hit}}(u)=\sum_k \pi_k h_k(u)+r_u(u),\qquad "
     r"\sum_k \pi_k + p_u = 1$",
     "逐模态接触概率 + 模态外残差"),
    (7, 18,
     r"$P_{\mathrm{hit}}^{\mathrm{scene}}(u)=1-\prod_i\,(1-P_{\mathrm{hit}}^{(i)}(u))$",
     "多目标场景联合"),
    (7, 19,
     r"$P_{\mathrm{hit}}(u)\leq \varepsilon$",
     "机会约束"),
    (8, 20,
     r"$A_c=1-\min_{u\in U_c}P_{\mathrm{hit}}(u),\quad "
     r"A_e=1-\min_{u\in U_e}P_{\mathrm{hit}}(u),\quad "
     r"U_c\subseteq U_e\Rightarrow A_c\leq A_e$",
     "两级可保证水平"),
    (11, 2,
     r"$\rho_\tau(y,q)=\max\{\tau(y-q),\;(\tau-1)(y-q)\}$",
     "分位数损失"),
    (13, 20,
     r"$\sigma'=\hat{q}_\sigma\,/\,\sqrt{-2\ln\alpha},\qquad "
     r"\sqrt{-2\ln 0.05}=2.448$",
     "共形尺度"),
    (14, 16,
     r"$p_t=\left[\Phi\!\left(\frac{a_L-d_L}{\sigma_L}\right)-"
     r"\Phi\!\left(\frac{-a_L-d_L}{\sigma_L}\right)\right]"
     r"\left[\Phi\!\left(\frac{a_W-d_W}{\sigma_W}\right)-"
     r"\Phi\!\left(\frac{-a_W-d_W}{\sigma_W}\right)\right]$",
     "解析接触积分"),
    (15, 20,
     r"$r_u(u)=p_u\cdot P(\mathrm{contact}\mid\mathrm{miss},u),\qquad "
     r"\sigma_{\mathrm{reach}}(t)=\frac{1}{4}a_{\max}t^{2}$",
     "模态外风险与可达半径"),
]


def render(tex, out_png):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=FS, color="black")
    fig.savefig(out_png, dpi=400, transparent=True,
                bbox_inches="tight", pad_inches=PAD)
    plt.close(fig)
    from PIL import Image
    with Image.open(out_png) as im:
        w_px, h_px = im.size
    # 400 dpi 保存 ⇒ 英寸尺寸 = px / 400；同时把 pts 换算回来
    return w_px / 400.0, h_px / 400.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", default=None, help="输出的 pptx，默认加 _fixed 后缀")
    ap.add_argument("--imgdir", default=None)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    imgdir = a.imgdir or os.path.join(os.path.dirname(os.path.abspath(a.deck)),
                                      "_formula_png")
    os.makedirs(imgdir, exist_ok=True)

    sizes = {}
    for slide_no, sid, tex, desc in FORMULAS:
        png = os.path.join(imgdir, "s%02d_%d.png" % (slide_no, sid))
        w, h = render(tex, png)
        sizes[(slide_no, sid)] = (png, w, h)
        print("s%-2d id%-3d %-22s %.2f x %.2f in" % (slide_no, sid, desc, w, h))

    if not a.apply:
        print("\n（仅出图，未写入；加 --apply 写回 pptx）")
        return 0

    from pptx import Presentation
    from pptx.util import Inches, Emu
    prs = Presentation(a.deck)
    n = 0
    for (slide_no, sid), (png, w, h) in sizes.items():
        slide = prs.slides[slide_no - 1]
        shp = next((s for s in slide.shapes if s.shape_id == sid), None)
        if shp is None:
            print("  跳过 s%d id%d：找不到" % (slide_no, sid), file=sys.stderr)
            continue
        cx = shp.left + shp.width / 2
        cy = shp.top + shp.height / 2
        if w > MAX_W:
            k = MAX_W / w
            w, h = w * k, h * k
        new_w, new_h = Inches(w), Inches(h)
        left = int(cx - new_w / 2)
        top = int(cy - new_h / 2)
        old = shp.name
        shp._element.getparent().remove(shp._element)
        pic = slide.shapes.add_picture(png, left, top, new_w, new_h)
        pic.name = old
        n += 1
        print("  替换 s%d id%d → %.2f x %.2f in，中心保持" % (slide_no, sid, w, h))

    out = a.out or a.deck.replace(".pptx", "_fixed.pptx")
    prs.save(out)
    print("\n写入 %s（%d 张）" % (out, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
