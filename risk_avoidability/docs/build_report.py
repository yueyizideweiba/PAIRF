#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 md 生成 docx/pdf 的排版管线（v2 的管线在会话间丢失，这里重建并固化）。

做四件事，缺一不可：
  1. 引用编号：按 `[@key]` 的**首次出现顺序**编号，写成 [n] 或 [n,m]。
     v2 的参考文献表就是这个口径（74 条与首次出现顺序逐条对得上），所以新增文献
     不会打乱已有编号，只是整体重排。
  2. 参考文献表：正文尾部按编号输出，段落样式用 custom-style="Reference Item"。
  3. 目录：目录条目与 v2 完全一致（标题没增删），直接把 v2 的 TOC 段落 XML 复制过来，
     保住制表位与前导点，只改页码。
  4. 页码两遍：先渲染一遍得到 PDF，从 PDF 里查每个标题落在第几页，再写回去重排。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
FIGS = os.path.join(ROOT, "runs", "figs")


def load_refs(path: str) -> dict:
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        key, text = line.split("\t", 1)
        out[key.strip()] = text.strip()
    return out


CITE = re.compile(r"(?:\[@[^\]]+\])+")


def number_citations(md: str, numbered: bool = True):
    order: list[str] = []

    def keys_of(block: str):
        ks = []
        for m in re.finditer(r"@([A-Za-z0-9_\-:]+)", block):
            ks.append(m.group(1))
        return ks

    for m in CITE.finditer(md):
        for k in keys_of(m.group(0)):
            if k not in order:
                order.append(k)
    num = {k: i + 1 for i, k in enumerate(order)}

    def sub(m):
        ks = []
        for k in keys_of(m.group(0)):
            if k not in ks:
                ks.append(k)
        if not numbered:
            return ""
        # v2 的引用是**上标**，多条并列写成 [4][5] 而不是 [4,5]
        return "^" + "".join("[%d]" % num[k] for k in ks) + "^"

    return CITE.sub(sub, md), order, num


def build_refs_block(order, refs, numbered: bool = True) -> str:
    missing = [k for k in order if k not in refs]
    if missing:
        raise SystemExit("参考文献表缺条目：%s" % missing)
    lines = ['::: {custom-style="Reference Item"}']
    for i, k in enumerate(order, 1):
        lines.append(("[%d] " % i if numbered else "") + refs[k])
        lines.append("")
    lines.append(":::")
    return "\n".join(lines)


HEAD = re.compile(r"^(#{1,3})\s+(.*?)\s*$")


def headings(md: str):
    out = []
    for line in md.split("\n"):
        m = HEAD.match(line)
        if m:
            out.append((len(m.group(1)), m.group(2).strip()))
    return out


def run(cmd, **kw):
    print("  $", " ".join(cmd) if isinstance(cmd, list) else cmd)
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + "\n" + r.stderr)
        raise SystemExit("命令失败：%r" % (cmd,))
    return r


def pdf_pages_text(pdf: str):
    """把 PDF 逐页转成一段文本，返回 list[str]（下标 0 = 第 1 页）。"""
    tmp = pdf + ".txt"
    run(["pdftotext", "-layout", "-enc", "UTF-8", pdf, tmp])
    raw = open(tmp, encoding="utf-8").read()
    return raw.split("\f")


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _is_toc_page(raw: str) -> bool:
    """目录页的特征：满屏点线。正文里不会连续出现三个以上的点串。

    这一步不能省：目录页含全部标题文本，若参与匹配，每个标题都会命中
    目录页（v3 首轮就是这样把 1–6 章全标成第 2、3 页的）。
    """
    if raw.count("....") >= 3:
        return True
    n = _norm(raw)
    return n.startswith("目录") or n.startswith("目　录")


def page_map(pages, heads, anchor_body: str):
    """返回 {标题: 页号}，页号从「摘要」所在页算作 1。"""
    npages = [_norm(p) for p in pages]
    body = npages.index(next(p for p in npages if _norm(anchor_body)[:24] in p))
    skip = {i for i, p in enumerate(pages) if _is_toc_page(p)}
    out = {}
    for _lvl, title in heads:
        t = _norm(title)
        for i in range(body, len(npages)):
            if i in skip:
                continue
            if t in npages[i]:
                out[title] = i - body + 1
                break
    return out, body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=os.path.join(DOCS, "research_report_2026-12-02_v3.md"))
    ap.add_argument("--refs", default=os.path.join(DOCS, "refs_2026-12-02.tsv"))
    ap.add_argument("--base", default=os.path.join(DOCS, "research_report_2026-12-02_v2.docx"),
                    help="v2 的 docx：既做 pandoc 的 reference-doc，也提供目录段落 XML")
    ap.add_argument("--out", default=os.path.join(DOCS, "research_report_2026-12-02_v3.docx"))
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--no-cite-numbers", action="store_true",
                    help="正文不插上标编号，文献表也不带序号（正文按首次出现排序）")
    a = ap.parse_args()

    from docx import Document

    refs = load_refs(a.refs)
    md = open(a.md, encoding="utf-8").read()
    body_md, order, num = number_citations(md, numbered=not a.no_cite_numbers)
    print("引用 %d 条，文献表 %d 条" % (len(order), len(refs)))

    # ---- 图：md 里写 figs/xxx.png，pandoc 在 docs/ 下解析
    figdir = os.path.join(DOCS, "figs")
    os.makedirs(figdir, exist_ok=True)
    used = set(re.findall(r"\]\((figs/[^)]+)\)", body_md))
    for rel in used:
        src = os.path.join(FIGS, os.path.basename(rel))
        if not os.path.isfile(src):
            raise SystemExit("缺图：%s" % src)
        shutil.copy2(src, os.path.join(DOCS, rel))

    # ---- 占位符
    tox = "\n".join(["```{=openxml}",
                      '<w:p><w:r><w:br w:type="page"/></w:r></w:p>',
                      "```", ""])
    # v2 的版式是：分页由「目　录」标题段的 pageBreakBefore 与 \newpage 提供，
    # @@PB@@ 只是 md 里的分隔标记，替换成空行（若也换成硬分页会多出空白页）。
    body_md = body_md.replace("@@PB@@", "\n").replace("\\newpage", tox)
    toc_marker = "TOCPLACEHOLDER0001"
    body_md = body_md.replace("<!--TOC-->", "\n%s\n" % toc_marker)
    body_md = body_md.replace("<!--REFS-->",
                              build_refs_block(order, refs,
                                               numbered=not a.no_cite_numbers))
    body_md = body_md.replace("<!--PART4-->", "")

    # 列宽提示：md 里表格前一行写 <!--cols: 2.6,3.4,3.2,3.2,3.0-->（单位 cm），
    # 按表格在文中出现的次序依次生效。五列长表靠自动分配会挤出两字一行的窄列。
    hints = []
    for m in re.finditer(r"<!--cols:\s*([0-9.,\s]+?)-->", body_md):
        hints.append([float(x) for x in m.group(1).split(",") if x.strip()])
    body_md = re.sub(r"<!--cols:[^>]*-->", "", body_md)

    heads = headings(body_md)
    toc_entries = [(lvl, t) for lvl, t in heads if lvl <= 2]
    work = os.path.join(DOCS, "_build.md")
    open(work, "w", encoding="utf-8").write(body_md)

    def emit(toc_pages: dict):
        run(["pandoc", work, "-f", "markdown+pipe_tables+implicit_figures",
             "-o", a.out, "--reference-doc", a.base, "--resource-path", DOCS])
        doc = Document(a.out)
        _patch(doc, toc_pages, toc_marker, a.base, toc_entries, hints)
        doc.save(a.out)

    # ---- 第一遍：目录页码先填 0，拿到与终稿一致的版式
    emit({t: 0 for _l, t in heads})
    if a.no_pdf:
        print("done ->", a.out)
        return

    pdf = os.path.splitext(a.out)[0] + ".pdf"
    run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", DOCS, a.out])
    pages = pdf_pages_text(pdf)
    # 摘要正文首句当锚点：目录页会包含标题，但不会包含这句
    anchor = "自动驾驶决策所需要的风险信息"
    pm, body_page = page_map(pages, heads, anchor)
    print("PDF 共 %d 页，正文起始于 PDF 第 %d 页" % (len(pages), body_page + 1))
    miss = [t for _l, t in heads if t not in pm]
    if miss:
        print("  ! 未定位到页码：%s" % miss)

    # ---- 第二遍：写回真实页码
    emit(pm)
    run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", DOCS, a.out])
    print("done ->", a.out)


def _disp_len(s: str) -> float:
    """显示宽度：中文按 1，西文按 0.55，够用来估列宽。"""
    return sum(1.0 if ord(ch) > 127 else 0.55 for ch in s)


def _alloc_widths(scores, total, lo, hi):
    """按分数比例分配 total，带逐列上下限的水位法。lo/hi 可以是标量或列表。"""
    n = len(scores)
    if not isinstance(lo, (list, tuple)):
        lo = [lo] * n
    if not isinstance(hi, (list, tuple)):
        hi = [hi] * n
    if sum(lo) > total:                       # 下限之和超宽时等比压缩
        k = total / sum(lo)
        lo = [x * k for x in lo]
    w = [0.0] * n
    free = list(range(n))
    remaining = total
    while free:
        s = sum(scores[i] for i in free) or 1.0
        changed = False
        for i in list(free):
            wi = remaining * scores[i] / s
            if wi < lo[i] - 1e-9:
                w[i] = lo[i]
                free.remove(i)
                remaining -= lo[i]
                changed = True
            elif wi > hi[i]:
                w[i] = hi[i]
                free.remove(i)
                remaining -= hi[i]
                changed = True
        if not changed:
            s = sum(scores[i] for i in free) or 1.0
            for i in free:
                w[i] = remaining * scores[i] / s
            break
    return w


def _fit_tables(doc, total_in: float = 6.05, hints=None):
    """把所有表改成固定列宽，宽度按内容分配。没有这一步，LibreOffice 会把
    pandoc 的 pct=0 表排到版心之外，转出的 PDF 只剩第一列。"""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls, qn
    from docx.shared import Inches

    hints = list(hints or [])
    for ti, t in enumerate(doc.tables):
        rows = t.rows
        if not rows:
            continue
        ncol = len(rows[0].cells)
        if ncol == 0:
            continue

        scores = []
        mins = []
        for j in range(ncol):
            vals = []
            maxtok = 4.0
            for r in rows:
                try:
                    txt = r.cells[j].text.replace("\n", " ")
                except IndexError:
                    continue
                vals.append(_disp_len(txt))
                for tok in re.split(r"\s+", txt.strip()):
                    # 中文可以在任意字之间断行，只有连续的西文/数字串才构成
                    # 不可断的「最长词」；否则整格中文会被当成 2.7 in 的下限，
                    # 把第一列压到连人名都放不下。
                    if re.search(r"[\u4e00-\u9fff]", tok):
                        continue
                    maxtok = max(maxtok, _disp_len(tok))
            if not vals:
                vals = [6.0]
            head = vals[0]
            body = vals[1:] or [head]
            body.sort()
            # 取 80 分位而非最大值：个别长句不该决定整列宽度
            q = body[min(len(body) - 1, int(0.8 * len(body)))]
            scores.append(max(head * 0.85, q, 4.0))
            # 下限按「最长不可断词」算，避免 highD 被劈成 high/D
            mins.append(min(maxtok * 0.118 + 0.12, total_in * 0.45))

        hi = total_in * 0.52
        widths = _alloc_widths(scores, total_in, mins, hi)
        if ti < len(hints) and hints[ti] and len(hints[ti]) == ncol:
            w = [x / 2.54 for x in hints[ti]]
            widths = [x * total_in / sum(w) for x in w]

        # 首列是中文短标签（变体/判据配置）时，等分宽度会被单元格内边距吃掉
        # 一个字以上，"去边界门控"这类五字标签会被劈成两行。给首列一个下限，
        # 其余列按原比例收缩，总宽不变。
        try:
            head0 = rows[0].cells[0].text.strip()
        except IndexError:
            head0 = ""
        if head0 in ("变体", "判据配置", "对比项") and widths[0] < 1.12:
            need = 1.12 - widths[0]
            rest = sum(widths[1:]) or 1.0
            widths = [1.12] + [w - need * w / rest for w in widths[1:]]

        tbl = t._tbl
        tblPr = tbl.tblPr
        for tag in ("w:tblLayout", "w:tblW"):
            el = tblPr.find(qn(tag))
            if el is not None:
                tblPr.remove(el)
        tblPr.append(parse_xml('<w:tblW %s w:w="%d" w:type="dxa"/>'
                               % (nsdecls("w"), int(total_in * 1440))))
        tblPr.append(parse_xml('<w:tblLayout %s w:type="fixed"/>' % nsdecls("w")))

        grid = tbl.find(qn("w:tblGrid"))
        if grid is None:
            grid = parse_xml("<w:tblGrid %s/>" % nsdecls("w"))
            tbl.insert(list(tbl).index(tblPr) + 1, grid)
        for gc in list(grid):
            grid.remove(gc)
        for j in range(ncol):
            grid.append(parse_xml('<w:gridCol %s w:w="%d"/>'
                                  % (nsdecls("w"), int(widths[j] * 1440))))

        # 表内字号：10 pt；列数 ≥5 的长表 9 pt。12 pt 时「不可规避」这类
        # 五字标签会被列宽劈成三行，表格比正文还占地方。
        sz = "20" if ncol < 5 else "18"
        for row in rows:
            for c in row.cells:
                for p_ in c.paragraphs:
                    for r_ in p_.runs:
                        old = r_._r.find(qn("w:rPr"))
                        if old is not None:
                            r_._r.remove(old)
                        r_._r.insert(0, parse_xml(
                            '<w:rPr %s><w:sz w:val="%s"/><w:szCs w:val="%s"/></w:rPr>'
                            % (nsdecls("w"), sz, sz)))

        # 表头跨页重复：1-1 这类长表必然会分页，续页没有表头会读不懂列义
        if rows:
            trpr = rows[0]._tr.get_or_add_trPr()
            if trpr.find(qn("w:tblHeader")) is None:
                trpr.append(parse_xml("<w:tblHeader %s/>" % nsdecls("w")))

        for r in rows:
            cells = r.cells
            for j in range(min(ncol, len(cells))):
                # 合并单元格会重复返回同一 tc，跳过以免把宽度写乱
                if j > 0 and cells[j]._tc is cells[j - 1]._tc:
                    continue
                cells[j].width = Inches(widths[j])

        # 三线表的底线：参考样式只给了表顶线与表头下划线，末行没有底线时
        # 整张表看上去像被截断。这里给末行补齐底线。
        last = rows[-1]
        for c in last.cells:
            tcPr = c._tc.get_or_add_tcPr()
            el = tcPr.find(qn("w:tcBorders"))
            if el is None:
                el = parse_xml("<w:tcBorders %s/>" % nsdecls("w"))
                tcPr.append(el)
            for tag in ("w:top", "w:left", "w:right", "w:insideH", "w:insideV"):
                old_b = el.find(qn(tag))
                if old_b is not None:
                    el.remove(old_b)
            el.append(parse_xml('<w:bottom %s w:val="single" w:sz="8" w:space="0"/>'
                                % nsdecls("w")))


def _toc_line_xml(level, title, page, width_twips):
    """生成一条目录段落：左标题、点线制表位、右页码。

    v2 的目录 XML 直接照抄会让条目与正文结构脱节（v4 改成五章后，旧目录里
    还留着「2 可规避性的形式化描述」）。这里按 md 的实际标题重新生成，
    只列到二级，保证目录与正文一一对应，并控制在一页之内。
    """
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    esc = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    ind = 0 if level == 1 else 420
    before = 90 if level == 1 else 0
    rpr = ('<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
           'w:eastAsia="宋体"/>%s<w:sz w:val="24"/></w:rPr>'
           % ("<w:b/>" if level == 1 else '<w:b w:val="0"/>'))
    xml = ('<w:p %s><w:pPr>'
           '<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="%d"/></w:tabs>'
           '<w:spacing w:line="240" w:lineRule="auto" w:before="%d" w:after="0"/>'
           '<w:ind w:left="%d" w:firstLine="0"/>'
           '</w:pPr>'
           '<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>'
           '<w:r>%s<w:tab/></w:r>'
           '<w:r>%s<w:t>%d</w:t></w:r></w:p>'
           % (nsdecls("w"), width_twips, before, ind, rpr, esc, rpr, rpr, page or 0))
    return parse_xml(xml)


def _patch(doc, toc_pages, marker, base_path, toc_entries=None, hints=None):
    """把目录段落换进来，并把「表：」开头的段落设成 Table Caption。"""
    from docx import Document

    base = Document(base_path)

    # 目录：标题段落（目　录）+ 条目
    anchor = None
    for p in doc.paragraphs:
        if marker in p.text:
            anchor = p
            break
    if anchor is None:
        raise SystemExit("找不到目录占位段")
    # md 里那行加粗的「目　录」换成 v2 的标题段（含居中与分页属性）
    for p in doc.paragraphs:
        if p.text.strip() in ("目　录", "目录"):
            p._p.addnext(copy.deepcopy(base.paragraphs[7]._p))
            p._p.getparent().remove(p._p)
            break

    sec = doc.sections[0]
    tw = int((sec.page_width - sec.left_margin - sec.right_margin) / 635.0)
    entries = toc_entries or [(1, "摘要")]
    for level, title in entries:
        anchor._p.addprevious(
            _toc_line_xml(level, title, toc_pages.get(title), tw))
    anchor._p.getparent().remove(anchor._p)

    # 表格列宽：pandoc 产出的表是 w:tblW pct=0 + 空 tblGrid，Word 能自动铺满，
    # LibreOffice 却按内容一路向右排，结果只剩第一列在版心内，其余列全部溢出到
    # 页面外（v3 的 4-1 至 4-4 就是这样被裁掉的）。这里对每张表按内容重算列宽，
    # 统一切成 15.4 cm 的固定布局。
    _fit_tables(doc, hints=hints)

    # 表题
    for p in doc.paragraphs:
        if p.text.startswith("表：") or re.match(r"^表\s*[0-9A-Z]+-[0-9]+\u3000", p.text):
            try:
                p.style = doc.styles["Table Caption"]
            except KeyError:
                pass

    _restyle(doc)

    # 摘要正文：单倍行距。小四 + 1.15 倍时，关键词行总会被挤到第二页单独成页
    ps = doc.paragraphs
    try:
        i0 = next(i for i, x in enumerate(ps) if x.text.strip() == "摘要")
        i1 = next(i for i, x in enumerate(ps) if x.text.strip().startswith("关键词"))
    except StopIteration:
        i0 = i1 = -1
    for x in ps[i0 + 1:i1]:
        ppr = x._p.pPr
        if ppr is None:
            continue
        sp = ppr.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}spacing')
        if sp is not None:
            sp.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}line', '240')

    # 关键词行：五号、不缩进、段前 6 pt。小四时它会被挤到摘要页之后单独成页
    for p in doc.paragraphs:
        if p.text.strip().startswith("关键词"):
            from docx.oxml import parse_xml
            from docx.oxml.ns import nsdecls
            ppr = p._p.pPr
            if ppr is not None:
                sp = ppr.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}spacing')
                if sp is not None:
                    sp.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}before', '120')
            for r in p.runs:
                r._r.insert(0, parse_xml(
                    '<w:rPr %s><w:sz w:val="21"/></w:rPr>' % nsdecls("w")))
            break



# 每个样式在 v2 里的 run 属性（从 v2 抽样得到）。pandoc 生成的 run 不带 rPr，
# 于是字号回落到 Normal 的 12 pt、中文字体回落到默认值，整篇会比 v2 高一头。
# 这里逐个 run 补回，并补上 v2 的段前段后与行距。
RUN_RPR = {
    "Title":         ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                      'w:eastAsia="黑体"/><w:b/><w:sz w:val="44"/>'),
    "Subtitle":      ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                      'w:eastAsia="黑体"/><w:b w:val="0"/><w:sz w:val="28"/>'),
    "Heading 1":     ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                      'w:eastAsia="黑体"/><w:b/><w:sz w:val="32"/>'),
    "Heading 2":     ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                      'w:eastAsia="黑体"/><w:b/><w:sz w:val="28"/>'),
    "Heading 3":     ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                      'w:eastAsia="黑体"/><w:b/><w:sz w:val="24"/>'),
    "Body Text":     ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                      'w:eastAsia="宋体"/><w:b w:val="0"/><w:sz w:val="24"/>'),
    "First Paragraph": ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                        'w:eastAsia="宋体"/><w:b w:val="0"/><w:sz w:val="24"/>'),
    "Image Caption": ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                      'w:eastAsia="宋体"/><w:b w:val="0"/><w:sz w:val="21"/>'),
    "Table Caption": ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                      'w:eastAsia="黑体"/><w:b/><w:sz w:val="21"/>'),
    "Reference Item": ('<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
                       'w:eastAsia="宋体"/><w:b w:val="0"/><w:sz w:val="20"/>'),
    "Source Code":   ('<w:rStyle w:val="VerbatimChar"/><w:rFonts w:ascii="Consolas" '
                      'w:hAnsi="Consolas" w:eastAsia="宋体"/><w:b w:val="0"/>'
                      '<w:sz w:val="18"/>'),
}

# 段落间距（twips / 行距倍数）：v2 正文 276 行距、段后 0；表题 keepNext 且段前 200
PPR_SPACING = {
    "Body Text":       'w:line="276" w:lineRule="auto" w:after="0"',
    "First Paragraph": 'w:line="276" w:lineRule="auto" w:after="0"',
    "Heading 2":       'w:line="276" w:lineRule="auto" w:after="0"',
    "Heading 3":       'w:line="276" w:lineRule="auto" w:after="0"',
    "Image Caption":   'w:line="276" w:lineRule="auto" w:after="0"',
    "Reference Item":  'w:line="240" w:lineRule="auto" w:after="0"',
    "Table Caption":   'w:line="276" w:lineRule="auto" w:after="60" w:before="200"',
}
NO_INDENT = ("Title", "Subtitle", "Heading 1", "Heading 2", "Heading 3",
             "Table Caption", "Source Code")


def _restyle(doc):
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    for p in doc.paragraphs:
        st = p.style.name
        rpr = RUN_RPR.get(st)
        if rpr is None:
            continue
        for r in p.runs:
            old = r._r.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rPr")
            if old is not None:
                r._r.remove(old)
            r._r.insert(0, parse_xml("<w:rPr %s>%s</w:rPr>" % (nsdecls("w"), rpr)))
        ppr = p._p.pPr
        if ppr is None:
            ppr = parse_xml("<w:pPr %s/>" % nsdecls("w"))
            p._p.insert(0, ppr)
        sp = PPR_SPACING.get(st)
        if sp:
            old = ppr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}spacing")
            if old is not None:
                ppr.remove(old)
            ppr.append(parse_xml("<w:spacing %s %s/>" % (nsdecls("w"), sp)))
        if st in NO_INDENT:
            if ppr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}ind") is None:
                ppr.append(parse_xml('<w:ind %s w:firstLine="0"/>' % nsdecls("w")))

    # 表格里的正文：v2 是 8.5 pt 的 Compact；逐篇对照表更长，压到 7.5 pt。
    # 单元格段落会继承 Body Text 的首行缩进与 1.5 倍行距 —— 缩进吃掉列宽后
    # highD 这类短词也会被劈开，行距又把表撑高，所以段落属性也要一并清掉。
    from docx.oxml.ns import qn
    for t in doc.tables:
        try:
            long_table = "代表工作" in t.rows[0].cells[0].text
        except IndexError:
            long_table = False
        sz = "15" if long_table else "17"
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    for r in p.runs:
                        old = r._r.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rPr")
                        if old is not None:
                            r._r.remove(old)
                        r._r.insert(0, parse_xml(
                            '<w:rPr %s><w:sz w:val="%s"/><w:szCs w:val="%s"/></w:rPr>'
                            % (nsdecls("w"), sz, sz)))
                    pf = p.paragraph_format
                    pf.first_line_indent = 0
                    pf.left_indent = 0
                    pf.right_indent = 0
                    pf.space_before = 0
                    pf.space_after = 0
                    pf.line_spacing = 1.0


if __name__ == "__main__":
    main()
