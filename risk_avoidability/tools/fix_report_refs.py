#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把报告里未解析的 @fig:xxx 交叉引用换成「图 n-k」，并给图注加编号。

起因：md 里用 pandoc-crossref 的写法 `![说明](figs/x.png){#fig:key}` 与正文
`图 @fig:key`，但构建管线没有装 pandoc-crossref，PDF 里就原样印出
“图 @fig:framework”。这里不依赖插件，按“章节号-图序”直接写死编号：
第 n 章的第 k 张图编为 图 n-k，图注前加同样的编号。

用法：
    python tools/fix_report_refs.py            # 就地改 docs/research_report_2026-12-02_v3.md
"""
from __future__ import annotations

import io
import os
import re
import sys

DOC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "docs", "research_report_2026-12-02_v3.md")

CHAP = re.compile(r"^#\s+(\d+)\s")
FIG = re.compile(r"!\[(.*?)\]\((figs/[^)]+)\)\{#fig:([A-Za-z0-9_\-]+)[^}]*\}")


def main() -> int:
    lines = io.open(DOC, encoding="utf-8").read().split("\n")

    chap = 0
    counters: dict[int, int] = {}
    label: dict[str, str] = {}
    for i, line in enumerate(lines):
        m = CHAP.match(line)
        if m:
            chap = int(m.group(1))
            continue
        fm = FIG.search(line)
        if fm:
            counters[chap] = counters.get(chap, 0) + 1
            num = "图 %d-%d" % (chap, counters[chap])
            label[fm.group(3)] = num
            alt, path, key = fm.group(1), fm.group(2), fm.group(3)
            if not alt.startswith("图 "):
                lines[i] = "![%s　%s](%s){#fig:%s}" % (num, alt, path, key)
                # 保留原有的其余属性
                rest = line[fm.end():]
                lines[i] = lines[i].rstrip() + rest

    txt = "\n".join(lines)
    missing = set()

    def sub(m):
        k = m.group(1)
        if k not in label:
            missing.add(k)
            return m.group(0)
        return label[k]

    # 正文里已经写了「图」字的情况先处理，避免出现「图 图 4-4」
    txt = re.sub(r"图\s*@fig:([A-Za-z0-9_\-]+)", lambda m: sub(m), txt)
    txt = re.sub(r"@fig:([A-Za-z0-9_\-]+)", sub, txt)

    io.open(DOC, "w", encoding="utf-8").write(txt)
    print("编号 %d 张图" % len(label))
    for k, v in label.items():
        print("  %-16s %s" % (k, v))
    if missing:
        print("! 未找到的引用：%s" % sorted(missing), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
