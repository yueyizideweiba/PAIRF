from controller import length
import json


def scene(case="left", gap=10.5, d=0, g1=9.0, d1=13, d2=25, v=9.5):
    path, s, camera, traffic = {
        "left": (
            "curve",
            -12,
            [-40, 21, 52, 90],
            [
                ["car", -13 + d, 8],
                ["outer", -18 + d, 7.2],
                ["corner", -23, 5.5],
                ["opp", -9, 6.7],
                ["inbound", -20, 7.5],
                ["car", 6, 8.5],
            ],
        ),
        "weave": (
            "bturn",
            -11,
            [96, 23, 52, 90],
            [
                ["bsouth", -10 + d, 7.8],
                ["bouter", -16 + d, 7.0],
                ["bnorth", -25, 9.0],
                ["tright", 3, 8.0],
                ["bsouth", 12, 7.7],
                ["bnorth", -6, 9.0],
            ],
        ),
        "fork": (
            "hwest",
            -12,
            [-45, -54, 55, 90],
            [
                ["hcross", -8 + d, 8],
                ["houter", -17 + d, 7.1],
                ["hmerge", 6, 7.0],
                ["hpass", -23, 8.0],
                ["hright", 1, 6.0],
                ["hpass", 6, 7.6],
            ],
        ),
    }[case]
    return dict(
        case=case,
        gaps=[g1, gap],
        delay=[d1, d2],
        camera=camera,
        steps=200,
        poses=[
            [path, s, v],
            [path, s - length - g1, v],
            [path, s - 2 * length - g1 - gap, v],
        ]
        + traffic,
    )


if __name__ == "__main__":
    print(json.dumps({k: scene(k) for k in ["left", "fork", "weave"]}, indent=2))
