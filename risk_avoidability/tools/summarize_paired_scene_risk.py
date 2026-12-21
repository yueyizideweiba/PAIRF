"""Summarize the paired experiment without treating adjacent frames as independent cases."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ("inD", "rounD", "highD", "exiD")
TIERS = ("keep", "comfort", "emergency_only", "none")
WINDOW = ["dataset", "recording", "ego", "start"]
BINS = [0, .05, .25, .50, .75, .90, .95, 1]


def cross_window_pairs(valid):
    """Closest cross-tier pair per unordered pair of windows; descriptive examples only."""
    pairs = []
    for _, group in valid.groupby(["dataset", "cohort"]):
        rows = list(group[(group.p_keep > group.budget)].sort_values("p_keep").itertuples())
        candidates = {}
        for i, a in enumerate(rows):
            for b in rows[i+1:]:
                gap = b.p_keep-a.p_keep
                if gap > .02:
                    break
                wa, wb = (a.recording,a.ego,a.start), (b.recording,b.ego,b.start)
                if wa == wb or a.tier == b.tier or abs(a.budget-b.budget) > .005:
                    continue
                key = tuple(sorted((wa, wb)))
                item = (gap, a.frame, b.frame)
                if key not in candidates or item < candidates[key][0]:
                    candidates[key] = (item, a, b)
        for (gap, _, _), a, b in candidates.values():
            row = dict(dataset=a.dataset, cohort=a.cohort, delta_p_keep=gap)
            for label, x in (("a", a), ("b", b)):
                for col in ("recording", "ego", "start", "frame", "p_keep", "budget",
                            "field_static", "field_keep", "min_comfort", "min_emergency", "tier"):
                    row[col+"_"+label] = getattr(x,col)
            pairs.append(row)
    return sorted(pairs, key=lambda r:r["delta_p_keep"])


def run(folder):
    frames = pd.concat([pd.read_csv(folder / (ds + ".csv")) for ds in DATASETS],
                       ignore_index=True)
    assert not frames.duplicated(WINDOW + ["frame"]).any()
    assert frames.status.isin(["ok", "impact", "no_participant"]).all()
    frames.to_csv(folder / "frames.csv", index=False, encoding="utf-8-sig")
    valid = frames[frames.status == "ok"].copy()
    assert set(valid.tier) <= set(TIERS)
    valid["bin"] = np.searchsorted(BINS[1:-1], valid.p_keep, side="right")
    tables = []
    for (cohort, index), group in valid.groupby(["cohort", "bin"]):
        left, right = BINS[index:index+2]
        # One representative per window per bin, chosen without looking at the tier.
        order = group.assign(distance=(group.p_keep - (left+right)/2).abs())
        representatives = order.sort_values(["distance","frame"]).drop_duplicates(WINDOW)
        for unit, rows in [("frame", group), ("window", representatives)]:
            counts = rows.tier.value_counts()
            tables.append(dict(cohort=cohort, low=left, high=right, unit=unit, total=len(rows),
                               **{t:int(counts.get(t, 0)) for t in TIERS}))
    pd.DataFrame(tables).to_csv(folder/"risk_bins.csv", index=False, encoding="utf-8-sig")
    def outcomes(rows, key="tier"):
        return " / ".join(str(int((rows[key] == t).sum())) for t in TIERS)

    note = ["# 场景风险与避让等级的配对实验", "",
            f"共抽取 {len(frames.drop_duplicates(WINDOW))} 个窗口、{len(frames)} 个时刻。"
            "每个时刻的三种读数使用同一组经共形校准的 QTP 他车预测，向前 3 s，步长 0.2 s。"
            "统计对象为当前车体包围盒未检测到接触、60 m 内至少有一名其他参与者的时刻，最多取距离最近的五名。"
            "几何接触标记由数据集位姿及尺寸推算。确认实际事故还需事件记录。",
            "", "| 样本来源 | 窗口 | 抽样时刻 | 无参与者 | 几何接触 | 纳入 | 保持 / 舒适 / 仅紧急 / 均未达标 |",
            "|---|---:|---:|---:|---:|---:|---|"]
    for name, raw in frames.groupby("cohort"):
        rows = valid[valid.cohort == name]
        note.append(f"| {name} | {len(raw.drop_duplicates(WINDOW))} | {len(raw)} | "
                    f"{sum(raw.status=='no_participant')} | {sum(raw.status=='impact')} | "
                    f"{len(rows)} | {outcomes(rows)} |")
    note += ["", "paper 为论文中按交互风险筛选的窗口。unselected 为其他记录中按固定种子抽取的窗口，"
             "每个数据集四段记录，每段随机选择一辆至少有 265 帧的轿车，再随机确定 250 帧窗口。"
             "未按风险选择，但长轨迹和车型限制仍会影响样本构成。", "",
             "## 同一保持风险区间内的处置差异", "",
             "四个数按保持达标、保持超预算但舒适动作达标、仅紧急动作达标、候选库均未达标排列。"
             "风险分箱左闭右开，最后一箱含 1。按窗计数时，每窗每箱只取最接近箱中点的一帧，同距取较早帧。"
             "同一窗口可出现在不同风险箱，不能跨箱相加得到窗口总数。", "",
             "| 样本 | 保持风险 | 帧数 | 各档帧数 | 窗口数 | 各档代表窗数 |",
             "|---|---|---:|---|---:|---|"]
    for f,w in zip(tables[::2],tables[1::2]):
        note.append("| {} | {:.2f}–{:.2f} | {} | {} | {} | {} |".format(
            f["cohort"],f["low"],f["high"],f["total"]," / ".join(str(f[t]) for t in TIERS),
            w["total"]," / ".join(str(w[t]) for t in TIERS)))
    note += ["", "## 场强与动作判据", "",
             "场强对照用每辆他车各预测模态的二维椭圆核，核的尺度来自车身半轴和共形校准后的位置协方差。"
             "各模态按原概率加权，各车在同一预测时刻相加，再取 3 s 内峰值。"
             "field_static 在自车当前位置读数，field_keep 沿保持动作轨迹同步读数，用于检查查询位置的影响。"
             "两者都是无量纲场强，可大于 1。这里实现的是逐车叠加基线，未复现 RiskNet 或 DDRAM。"
             "动作求解器另含模态外接触项，p_keep_known 保存保持动作的已知模态分量。",
             "", "| 样本 | 保持风险 ≥0.90 时的处置 | 帧数 | 当前位置场强中位数 | 沿保持轨迹场强中位数 | 保持风险中位数 |",
             "|---|---|---:|---:|---:|---:|"]
    high = valid[valid.p_keep >= .90]
    for (name, t), g in high.groupby(["cohort", "tier"]):
        note.append(f"| {name} | {t} | {len(g)} | {g.field_static.median():.3f} | "
                    f"{g.field_keep.median():.3f} | {g.p_keep.median():.3f} |")
    note += ["", "## 原示例以外的复核与阈值敏感性", "",
             "下表排除 inD 记录 0 的两辆示例车 307 和 233；只统计保持风险 ≥0.90 的有效帧。"
             "项目默认使用求解器的逐帧有效预算；固定预算列对相同动作风险统一使用 0.05。", "",
             "| 样本 | 窗口数 | 帧数 | 项目预算四档帧数 | 固定 0.05 四档帧数 |", "|---|---:|---:|---|---|"]
    beyond = high[~((high.dataset=="inD") & (high.recording==0) & high.ego.isin([307,233]))]
    for name in sorted(frames.cohort.unique()):
        g=beyond[beyond.cohort==name]
        note.append(f"| {name} | {len(g.drop_duplicates(WINDOW))} | {len(g)} | {outcomes(g)} | {outcomes(g,'tier_fixed_005')} |")
    pairs = cross_window_pairs(valid)
    pair_cols = ["dataset","cohort","delta_p_keep"] + [
        c+"_"+s for s in ("a","b") for c in ("recording","ego","start","frame","p_keep",
        "budget","field_static","field_keep","min_comfort","min_emergency","tier")]
    pd.DataFrame(pairs, columns=pair_cols).to_csv(folder/"matched_examples.csv", index=False, encoding="utf-8-sig")
    note += ["", f"另检出 {len(pairs)} 对处置不同的窗口组合。要求同一数据集、同一来源、不同窗口，"
             "双方保持动作均超预算，保持风险差不超过 0.02，有效预算差不超过 0.005。每对窗口只保留风险差最小的一对帧。"
             "文件 matched_examples.csv 可逐对回查。筛选已使用处置等级，组合数只作举例，不用于估计发生比例。"]
    archive_deltas = []
    for ds in DATASETS:
        path = Path(__file__).resolve().parents[1]/"runs/paper"/(ds+".json")
        for case in json.loads(path.read_text("utf-8"))["cases"]:
            saved = {r["frame"]:r for r in case["series"]}
            paired = frames[(frames.cohort=="paper") & (frames.dataset==ds) &
                            (frames.recording==case["recording"]) & (frames.ego==case["ego"])]
            for r in paired.itertuples():
                if r.status == "no_participant" or r.frame not in saved:
                    continue
                old = saved[r.frame]
                archive_deltas.append([abs(r.p_keep-old["p_hit0"]),abs(r.min_comfort-(1-old["a_c"])),
                                       abs(r.min_emergency-(1-old["a_e"]))])
    if archive_deltas:
        worst = np.max(archive_deltas, axis=0)
        note += ["", f"按记录、自车与原始帧号复核 {len(archive_deltas)} 帧。相对既有论文时序，"
                 f"保持、舒适最小值和紧急最小值的绝对差最大分别为 {worst[0]:.3g}、{worst[1]:.3g}、{worst[2]:.3g}。"]
    note += ["", "该结果比较模型对同帧的不同读数。帧间相关，候选动作只在已有他车预测下评估。"
             "均未达标指给定动作库、预测时域和预算内没有达标动作。样本没有反事实实车避让结局，不能据此计算真实避撞成功率。",
             "", "默认复现命令为 `python tools/paired_scene_risk.py` 和 "
             "`python tools/summarize_paired_scene_risk.py`。逐帧数据包含窗口、原始帧号、参与者、"
             "场强、保持风险、两个动作集的最低风险与达标数、有效预算、最佳动作及筛选等级。"]
    (folder/"report.md").write_text("\n".join(note)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"runs/paired_scene_risk")
    run(parser.parse_args().out)
