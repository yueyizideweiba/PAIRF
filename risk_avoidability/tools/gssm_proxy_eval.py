#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Attach the released GSSM-current proxy scores to the v1 168-window pool.

The proxy file was produced by the official SafeBaseline model and contains
20,804 scored frames.  The v1 cpool has one additional case (exiD 19-906)
that is filtered out by the main label loader; this script keeps the original
case files and simply leaves that extra case without GSSM scores.
"""
from __future__ import annotations
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "runs", "benchmark", "cpool_strong")
OUT = os.path.join(ROOT, "runs", "benchmark", "cpool_strong_gssm")
GSSM = os.path.join(ROOT, "runs", "benchmark", "gssm", "proxy_gssm.csv.gz")


def main():
    proxy = pd.read_csv(GSSM)
    print("proxy frames", len(proxy), "unique",
          len(proxy.drop_duplicates(["ds", "r", "e", "f"])))
    gmap = {(str(r.ds), int(r.r), int(r.e), int(r.f)): float(r.GSSM)
            for r in proxy.itertuples()}
    os.makedirs(OUT, exist_ok=True)
    matched = missing = 0
    for p in sorted(glob.glob(os.path.join(SRC, "*.json"))):
        doc = json.load(open(p, encoding="utf-8"))
        for c in doc["cases"]:
            for r in c["rows"]:
                key = (c["dataset"], int(c["recording"]), int(c["ego"]), int(r["frame"]))
                v = gmap.get(key)
                if v is None:
                    missing += 1
                else:
                    r["s_gssm"] = v
                    matched += 1
        json.dump(doc, open(os.path.join(OUT, os.path.basename(p)), "w",
                            encoding="utf-8"), ensure_ascii=False)
    print("matched", matched, "missing", missing, "->", OUT)


if __name__ == "__main__":
    main()
