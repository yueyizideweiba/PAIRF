# -*- coding: utf-8 -*-
"""把散落在 docs/figs、docs/修订图件、runs/figs、runs/benchmark 的论文图件
汇总到 paper_assets/ 下，按用途分类，并生成图件清单。

只复制，不移动、不删除任何源文件。
"""
import csv
import hashlib
import os
import shutil
from collections import Counter

from PIL import Image

ROOT = r"D:\risk_avoidability"
OUT = os.path.join(ROOT, "paper_assets")

# 文件夹 -> 说明
CATS = {
    "01_framework": "总体框架与流程图（Fig.1）",
    "02_method": "方法原理示意图（判别几何、QTP、共形、解析估计、KG）",
    "03_results": "定量结果图（对比 ROC、指标、消融、时序、敏感性）",
    "04_cases": "场景案例图（轨迹、风险场、可规避动作集、四数据集案例）",
    "05_supplementary": "补充材料/附录候选图（概念图、前期理论图）",
    "06_sources": "可编辑源文件（drawio/svg）与车辆素材",
    "99_deprecated": "旧版本/汇报用图/已被取代，勿入正文",
}

# (源相对路径, 目标类别)
ENTRIES = []


def add(src, cat):
    ENTRIES.append((src.replace("/", "\\"), cat))


# ---------- 修订图件（当前质量最高的一套，含英文版） ----------
add(r"docs\修订图件\总体框架.drawio", "06_sources")
add(r"docs\修订图件\总体框架.pdf", "01_framework")
add(r"docs\修订图件\总体框架.png", "01_framework")
add(r"docs\修订图件\结构与案例\研究总体框架.png", "01_framework")
add(r"docs\修订图件\结构与案例\研究总体框架.svg", "06_sources")
add(r"docs\修订图件\结构与案例\QTP模型框架.png", "02_method")
add(r"docs\修订图件\结构与案例\QTP模型框架.svg", "06_sources")
add(r"docs\修订图件\结构与案例\时序知识图谱框架.png", "02_method")
add(r"docs\修订图件\结构与案例\时序知识图谱框架.svg", "06_sources")
for lang in ("en", "zh"):
    for kind in ("png", "pdf"):
        add(rf"docs\修订图件\结构与案例\消融对比_相态场_{lang}.{kind}", "03_results")
        add(rf"docs\修订图件\结构与案例\消融对比_风险场_{lang}.{kind}", "03_results")
for ds in ("inD", "rounD", "highD", "exiD"):
    add(rf"docs\修订图件\结构与案例\{ds}三行案例.png", "04_cases")
    add(rf"docs\修订图件\结构与案例\QTP预测与安全场_{ds}.png", "04_cases")
for car in ("橙红", "绿", "蓝", "银", "黄"):
    add(rf"docs\修订图件\车辆素材\{car}.png", "06_sources")

# ---------- runs\figs（en/zh + PDF 矢量） ----------
FR = {
    # 方法原理
    "fig_framework": "01_framework",
    "fig_principle_avoidable_set": "02_method",
    "fig_principle_qtp": "02_method",
    "fig_principle_conformal": "02_method",
    "fig_extra_resolution": "02_method",
    "fig_principle_kg": "02_method",
    "fig_extra_action_conditioned": "02_method",
    "fig_principle_representation": "02_method",
    "fig_principle_interaction": "02_method",
    # 结果
    "fig_ablation": "03_results",
    "fig_gate_arms": "03_results",
    "fig_extra_eps_sensitivity": "03_results",
    "fig_extra_phase_timeline": "03_results",
    "fig_cross_dataset_overview": "03_results",
    "fig_kg_epsilon": "03_results",
    "fig_kg_flips": "03_results",
    "fig_prediction_compare": "03_results",
    "fig_risk_field_compare": "03_results",
    # 案例
    "fig_field_threeway": "04_cases",
    # 补充
    "fig_principle_scenarios": "05_supplementary",
    "fig_principle_risk_sources": "05_supplementary",
    "fig_prior_friction": "05_supplementary",
    "fig_prior_phases": "05_supplementary",
    "fig_prior_combo": "05_supplementary",
}
for ds in ("inD", "rounD", "highD", "exiD"):
    FR[f"fig_avoidable_set_{ds}"] = "04_cases"
    FR[f"fig_scenario_{ds}"] = "04_cases"

for base, cat in FR.items():
    for lang in ("en", "zh"):
        for kind in ("png", "pdf"):
            add(rf"runs\figs\{base}_{lang}.{kind}", cat)

# ---------- runs\benchmark 留出集评测图（2026-12-09 对比实验，最新） ----------
for base in ("holdout_roc", "holdout_metrics", "holdout_ttw", "holdout_timeline"):
    for lang in ("en", "zh"):
        for kind in ("png", "svg"):
            add(rf"runs\benchmark\figs_clean\{base}_{lang}.{kind}", "03_results")

# ---------- 旧版/汇报用图，单独归档，避免误用 ----------
for base in ("fig_framework_v1_backup_zh.png", "fig_framework_v2_en.png",
             "fig_framework_v2_zh.png", "fig_framework_slide_en.png",
             "fig_framework_slide_zh.png", "fig_gate_slide_en.png",
             "fig_gate_slide_zh.png", "fig_kg_slide_en.png",
             "fig_kg_slide_zh.png", "fig_kg_slide2_en.png",
             "fig_kg_slide2_zh.png"):
    add(rf"runs\figs\{base}", "99_deprecated")
for base in ("holdout_roc", "holdout_metrics", "holdout_ttw", "holdout_timeline"):
    for lang in ("en", "zh"):
        add(rf"runs\benchmark\figs_holdout\{base}_{lang}.png", "99_deprecated")
for base in ("bench_roc", "bench_metrics", "bench_timeline"):
    for lang in ("en", "zh"):
        add(rf"runs\benchmark\figs\{base}_{lang}.png", "99_deprecated")
for base in ("_old_fig_framework_zh.png", "_old_fig_principle_qtp_zh.png"):
    add(rf"docs\figs\{base}", "99_deprecated")

# 图号建议：basename -> (fig号, 用途说明)
PURPOSE = {
    "总体框架": ("Fig.2a", "方法总体框架：主流程 + 两条 KG 通道（drawio 源文件可改；中文标注需英文化）"),
    "研究总体框架": ("Fig.2b", "一图讲完的复合框架：流程+KG两通道+案例+时序+决策（中文标注需英文化）"),
    "fig_framework": ("Fig.2a-EN", "脚本生成的英文框架图，可直接投稿（信息量少于 drawio 版）"),
    "fig_principle_scenarios": ("Fig.1", "四类 LevelX 场景的风险成因（高速公路/交叉口/环岛/匝道）"),
    "fig_principle_risk_sources": ("S1", "风险来源分解概念图"),
    "fig_principle_interaction": ("S2a", "交互建模概念图"),
    "fig_principle_representation": ("S2b", "风险表征概念图"),
    "fig_extra_action_conditioned": ("S2c", "动作条件语义：逐模态相加 vs 固定动作"),
    "fig_principle_avoidable_set": ("Fig.3", "两级可规避水平 A_c/A_e 与四级判别的几何含义"),
    "QTP模型框架": ("Fig.4a", "QTP 网络结构（因果空洞卷积+交叉注意力+模态查询；中文标注需英文化）"),
    "fig_principle_qtp": ("Fig.4a-EN", "QTP 结构 + 共形校准路径（英文脚本版）"),
    "fig_principle_conformal": ("Fig.4b", "分裂共形校准链条与 √(−2lnα) 尺度换算"),
    "fig_extra_resolution": ("Fig.5", "计数型估计量的分辨率下限 vs 解析积分"),
    "时序知识图谱框架": ("Fig.6a", "时序知识图谱快照、四族事件与两条通道（中文标注需英文化）"),
    "fig_principle_kg": ("Fig.6a-EN", "KG 两通道（英文脚本版）"),
    "fig_kg_epsilon": ("Fig.6b", "证据强度→风险预算 ε 的跟踪与回弹"),
    "fig_kg_flips": ("S3", "KG 事件类型与触发统计"),
    "fig_gate_arms": ("Fig.7", "边界通道：判决曲线抬高与 2×2 配对"),
    "fig_avoidable_set_inD": ("Fig.8", "可规避动作集随冲突收缩（inD）"),
    "fig_avoidable_set_rounD": ("Fig.8", "可规避动作集随冲突收缩（rounD）"),
    "fig_avoidable_set_highD": ("Fig.8", "可规避动作集随冲突收缩（highD）"),
    "fig_avoidable_set_exiD": ("Fig.8", "可规避动作集随冲突收缩（exiD）"),
    "fig_field_threeway": ("Fig.9", "同一估计量三种自车假设：占据场/不动作场/可规避场"),
    "holdout_roc": ("Fig.10a", "留出 recording 上的 ROC 对比（TTC/THW/RSS/NC Field）"),
    "holdout_metrics": ("Fig.10b", "TPR/FPR/TTW/TDCR/预警覆盖率宏平均（bootstrap 误差棒）"),
    "holdout_ttw": ("Fig.10c", "预警覆盖率×条件提前量：RSS 高 TTW 的来源"),
    "fig_ablation": ("Fig.11a", "逐组件消融：相态/漏危/误报/跨种子方差"),
    "消融对比_相态场": ("Fig.11b", "消融四臂的四级相态场（rounD/inD 两案例，英文版可直接用）"),
    "holdout_timeline": ("Fig.12a", "三个代表案例的时域曲线（含失败案例）"),
    "fig_extra_phase_timeline": ("Fig.12b", "12 个案例的相态演化时序带"),
    "inD三行案例": ("S4", "强/中/弱交互对照：场面积收缩与时序曲线（需英文化）"),
    "rounD三行案例": ("S4", "强/中/弱交互对照：场面积收缩与时序曲线（需英文化）"),
    "highD三行案例": ("S4", "强/中/弱交互对照：场面积收缩与时序曲线（需英文化）"),
    "exiD三行案例": ("S4", "强/中/弱交互对照：场面积收缩与时序曲线（需英文化）"),
    "消融对比_风险场": ("S5", "消融四臂的风险场对比"),
    "fig_extra_eps_sensitivity": ("S6a", "风险预算对判别力的敏感性"),
    "fig_cross_dataset_overview": ("S6b", "四数据集接触概率分布与相态构成"),
    "fig_prediction_compare": ("S7a", "QTP 与 CV/CA 基线的预测对比"),
    "fig_risk_field_compare": ("S7b", "本文可规避场与文献风险场的口径对比"),
    "fig_scenario_inD": ("S8", "inD 场景与轨迹示例"),
    "fig_scenario_rounD": ("S8", "rounD 场景与轨迹示例"),
    "fig_scenario_highD": ("S8", "highD 场景与轨迹示例"),
    "fig_scenario_exiD": ("S8", "exiD 场景与轨迹示例"),
    "QTP预测与安全场_inD": ("S9", "QTP 预测→共形→可保证场的完整链条（需英文化）"),
    "QTP预测与安全场_rounD": ("S9", "QTP 预测→共形→可保证场的完整链条（需英文化）"),
    "QTP预测与安全场_highD": ("S9", "QTP 预测→共形→可保证场的完整链条（需英文化）"),
    "QTP预测与安全场_exiD": ("S9", "QTP 预测→共形→可保证场的完整链条（需英文化）"),
    "fig_prior_friction": ("附录A", "摩擦圆与车辆能力边界（前期工作）"),
    "fig_prior_phases": ("附录A", "基于动作量的阶段划分（前期工作）"),
    "fig_prior_combo": ("附录A", "组合机动构造与校验（前期工作）"),
}


def purpose_of(name):
    stem = os.path.splitext(name)[0]
    for key, (fig, note) in PURPOSE.items():
        if stem.startswith(key):
            return fig, note
    if stem.startswith("fig_"):
        return "", ""
    return "", ""


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def img_size(p):
    if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        try:
            with Image.open(p) as im:
                return f"{im.width}x{im.height}"
        except Exception:
            return ""
    if p.lower().endswith(".svg"):
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                head = f.read(600)
            import re
            m = re.search(r'width="([\d.]+)"[^>]*height="([\d.]+)"', head)
            if m:
                return f"{int(float(m.group(1)))}x{int(float(m.group(2)))}"
        except Exception:
            return ""
    return ""


def main():
    os.makedirs(OUT, exist_ok=True)
    for cat in CATS:
        os.makedirs(os.path.join(OUT, cat), exist_ok=True)

    rows, missing, seen = [], [], {}
    for src_rel, cat in ENTRIES:
        src = os.path.join(ROOT, src_rel)
        if not os.path.isfile(src):
            missing.append(src_rel)
            continue
        digest = sha256(src)
        if digest in seen:
            rows.append([cat, os.path.basename(src), "", img_size(src), 0,
                         "", "重复：与 " + seen[digest] + " 内容相同（已保留后者，本文件未复制）"])
            continue
        dst = os.path.join(OUT, cat, os.path.basename(src))
        base, ext = os.path.splitext(dst)
        if os.path.exists(dst) and sha256(dst) == digest:
            pass  # 已就位且内容一致，不重复复制
        else:
            shutil.copy2(src, dst)  # 源已更新则覆盖，派生副本不另起名
        seen[digest] = os.path.relpath(dst, OUT)
        s = os.path.getsize(dst)
        fig, note = purpose_of(os.path.basename(src))
        lang = "zh" if "_zh" in os.path.basename(src) or any(
            ord(ch) > 127 for ch in os.path.basename(src)) else "en"
        rows.append([cat, os.path.basename(dst), fig, img_size(dst), round(s / 1024),
                     lang, note])

    order = {c: i for i, c in enumerate(CATS)}
    rows.sort(key=lambda r: (order.get(r[0], 9), r[2], r[1]))

    csv_path = os.path.join(OUT, "图件清单.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["类别", "文件名", "论文图号建议", "像素", "大小KB", "语言", "用途/说明"])
        w.writerows(rows)

    # 统计
    cnt = Counter(r[0] for r in rows if not r[6].startswith("重复"))
    total_mb = sum(
        os.path.getsize(os.path.join(OUT, r[0], r[1])) for r in rows
        if not r[6].startswith("重复") and os.path.isfile(os.path.join(OUT, r[0], r[1]))
    ) / 1048576

    print("copied categories:", dict(cnt))
    print(f"total {len(rows)} rows, {total_mb:.1f} MB")
    print("missing:", missing)
    # 分目录小清单，便于文件夹内自查
    for cat in CATS:
        sub = [r for r in rows if r[0] == cat and not r[6].startswith("重复")]
        with open(os.path.join(OUT, cat, "_清单.md"), "w", encoding="utf-8") as f:
            f.write(f"# {cat}　{CATS[cat]}\n\n")
            f.write("| 文件 | 图号建议 | 像素 | KB | 说明 |\n|---|---|---|---|---|\n")
            for r in sub:
                f.write(f"| {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[6]} |\n")
    return rows


if __name__ == "__main__":
    main()
