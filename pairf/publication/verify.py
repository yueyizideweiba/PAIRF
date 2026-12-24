"""Check the manuscript totals and optional spatial run."""

import sys
from pathlib import Path
from results import results


def check_grid(directory):
    import numpy as np

    for frame, counts in [
        (6736, [124, 58, 58, 28, 13, 38, 38, 51]),
        (21269, [42, 21, 21, 17, 4, 20, 20, 20]),
    ]:
        with np.load(directory / f"{frame}.npz") as scene:
            # Row 0 is the actual origin. The shifted grid starts in row 1.
            hit = scene["hit"][1:, None]
            pred = scene["res"][1:] > 0.5
            np.testing.assert_array_equal(pred[:, 1], pred[:, 2])
            errors = np.r_[(hit & ~pred).sum(0), (~hit & pred).sum(0)]
            np.testing.assert_array_equal(errors, counts)
            print(frame, "misses and false positives", errors)


if __name__ == "__main__":
    table = results()
    for policy, expected in [
        ("lean", (24, 144, 24, 0, 24, 54, 7)),
        ("one_responding", (62, 104, 26, 35, 27, 48, 15)),
    ]:
        actual = tuple(a + b for a, b in zip(table["A", policy], table["B", policy]))
        if actual != expected:
            raise ValueError((policy, actual, expected))
        print(policy, actual)
    if len(sys.argv) > 1:
        check_grid(Path(sys.argv[1]))
