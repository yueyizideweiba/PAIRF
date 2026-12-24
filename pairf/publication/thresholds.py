"""Compare fixed cutoffs and empirical false-positive budgets on each cohort separately."""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score


def compare(name, y, scores):
    y = np.asarray(y, dtype=bool)
    baseline = scores["peak"].to_numpy()
    budget = int(((baseline > 0.5) & ~y).sum())
    for method, series in scores.items():
        s = series.to_numpy()
        if not np.isfinite(s).all():
            raise ValueError(name)
        ap = average_precision_score(y, s)
        # Strict > threshold. Keep ties intact, never exceed the baseline FP budget.
        cutoff = np.sort(s[~y])[::-1][budget] if budget < (~y).sum() else -np.inf
        for label, t in [("fixed", 0.5), ("matched_FP_budget", cutoff)]:
            pred = s > t
            fp = int((pred & ~y).sum())
            if label == "matched_FP_budget" and fp > budget:
                raise AssertionError
            yield dict(
                sample=name,
                method=method,
                n=len(y),
                positive=int(y.sum()),
                AP=ap,
                protocol=label,
                threshold=t,
                miss=int((~pred & y).sum()),
                false_alarm=fp,
                recall=float(pred[y].mean()),
                precision=float(y[pred].mean()) if pred.any() else np.nan,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("spatial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ranking = pd.read_csv(args.ranking, float_precision="round_trip")
    rows = []
    for name, g in ranking.groupby("group"):
        rows.extend(compare(name, g.hit, g[["glr", "stable", "peak", "w"]]))
    for frame in (6736, 21269):
        df = pd.read_csv(args.spatial / f"{frame}.csv", float_precision="round_trip")
        scores = df[
            ["intensity_integral", "polygon_peak", "sample_peak", "first_contact"]
        ].copy()
        scores.columns = ["glr", "stable", "peak", "w"]
        rows.extend(compare(str(frame), df.replay_contact, scores))
    out = pd.DataFrame(rows)
    print(out[out.method.isin(["peak", "w"])].round(5).to_string(index=False))
    out.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
