"""Create synchronized annotated comparisons. All pixels under the markings are CARLA camera RGB.
Usage: python show25.py queue  (or merge / cross). --raw T/film prefers the simulator dumps.
"""

from pathlib import Path
import subprocess as sp, json, gzip, argparse, math
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from controller import length

p = argparse.ArgumentParser()
p.add_argument("case", choices=("queue", "merge", "cross"))
p.add_argument("--root", default=Path(__file__).parent, type=Path)
p.add_argument("--raw", type=Path)
p.add_argument("--font", default="/usr/local/share/fonts/simsun.ttc")
p.add_argument("--preview", type=int)
a = p.parse_args()
case = a.case
W = 1320
cross = case == "cross"
h = 498 if cross else 310
center = 305 if cross else h // 2
H = 72 + (h + 52) * 2 + 64
D = a.root
modes = ["coast" if cross else "noP", "mean"]
title = {
    "queue": "前车急刹后的车队追尾",
    "merge": "相邻车道并入后的连锁制动",
    "cross": "十字路口横向来车与连环碰撞",
}[case]
colors = ("#fed449", "#71e9a5", "#97cfff", "#ffa091")
bands = ("#944828", "#006b65")
paper = "#f6f9fa"
ink = "#122e43"
event_col = "#ae2d1d"


@lru_cache(None)
def font(size):
    return ImageFont.truetype(a.font, size)


def txt(draw, x, y, xstr, size=22, c=ink, bold=False, anchor="lm"):
    draw.text(
        (x, y),
        xstr,
        font=font(size),
        fill=c,
        stroke_width=int(bold and size >= 25),
        stroke_fill=c,
        anchor=anchor,
    )


class Film:
    def __init__(self, mode):
        key = f"{case}_{mode}"
        self.x = json.load(gzip.open(D / "logs" / (key + ".json.gz")))
        self.rows = self.x["log"]
        cam = self.x["camera"]
        self.cam = cam
        assert self.rows[-1]["step"] == 200
        self.events = {}
        for fr, i, j, _ in self.x["collisions"]:
            self.events.setdefault("".join(sorted((i, j))), fr - self.rows[0]["frame"])
        self.mode = mode
        self.raw = None
        self.s = cam["height"] // 2 - center
        if a.raw:
            self.raw = np.memmap(
                a.raw / case / (mode + ".bgra"),
                mode="r",
                shape=(201, cam["height"], W, 4),
                dtype="u1",
            )
        else:
            self.dec = sp.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-threads",
                    "2",
                    "-i",
                    str(D / "logs" / (key + ".mp4")),
                    "-frames:v",
                    str(a.preview + 1 if a.preview is not None else 201),
                    "-vf",
                    f"crop={W}:{h}:0:{self.s}:exact=1",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-threads",
                    "1",
                    "-",
                ],
                stdout=sp.PIPE,
            )
            self.last = -1
        self.onset = [
            next((r["step"] for r in self.rows if r["cmd"][j] > 0.5), None)
            for j in [0, 2, 3]
        ]

    def frame(self, k):
        if self.raw is not None:
            return Image.fromarray(self.raw[k, self.s : self.s + h, :, 2::-1])
        assert k > self.last
        while self.last < k:
            raw = self.dec.stdout.read(W * h * 3)
            assert len(raw) == W * h * 3
            self.last += 1
        return Image.frombytes("RGB", (W, h), raw)

    def point(self, k, i):
        c = self.cam
        row = self.rows[k]
        scale = (
            W
            * 0.5
            / (
                math.tan(math.radians(c["fov"] / 2))
                * (c["z"] - row["xyz"][i][2] - 0.95)
            )
        )
        return round(W / 2 + (row["x"][i] - c["x"]) * scale), round(
            center + (row["y"][i] - c["y"]) * scale
        )

    def scene(self, k, idx):
        image = self.frame(k)
        d = ImageDraw.Draw(image)
        pts = [self.point(k, i) for i in range(4)]
        for i, (x, y) in enumerate(pts):
            if not (0 <= x < W and 0 <= y < h):
                continue
            # Labels point at the corresponding vehicle roof, even after the crash.
            side = cross and i == 1
            w = 39 if i == 0 else 19
            cx = min(W - 45, max(44, x + (69 if side else 0)))
            cy = min(h - 23, max(23, y + (0 if side else -66)))
            l1, l2 = (
                ((x + 19, y), (cx - w, cy)) if side else ((x, y - 20), (cx, cy + 16))
            )
            d.line([l1, l2], ink, 4)
            d.line([l1, l2], colors[i], 2)
            d.rounded_rectangle(
                (cx - w, cy - 17, cx + w, cy + 17),
                radius=4,
                fill=ink,
                outline=colors[i],
                width=2,
            )
            txt(d, cx, cy, "自车E" if i == 0 else "EFRT"[i], 21, colors[i], True, "mm")
        for ev, j in self.events.items():
            if j <= k < j + 24 or (ev == "RT" and k >= j):
                x, y = np.mean([pts["EFRT".index(i)] for i in ev], axis=0)
                for width, color in [(4, "white"), (2, "#ec150c")]:
                    d.ellipse(
                        (x - 20, y - 20, x + 20, y + 20), outline=color, width=width
                    )
        if not cross:
            d.rectangle((13, h - 44, 605, h - 6), ink)
            txt(d, 24, h - 25, "制动起点", 20, "white")
            for n, i in enumerate((0, 2, 3)):
                val = self.onset[n]
                t = f"{val * 0.05:.2f} s" if val is not None and val <= k else "  --  "
                txt(d, 150 + 151 * n, h - 25, f"{'EFRT'[i]}   {t}", 22, colors[i])
        return image

    def band(self, d, y, k, idx):
        row = self.rows[k]
        first = self.onset[0]
        style = bands[idx]
        d.rectangle((0, y, W, y + 51), paper)
        d.rectangle((0, y, 228, y + 51), style)
        txt(
            d,
            114,
            y + 26,
            ("不干预自车" if cross else "去掉新增风险项 P")
            if not idx
            else "PAIRF 纵向控制",
            23,
            "white",
            True,
            "mm",
        )
        speed = math.hypot(row["v"][0], row["vy"][0])
        txt(d, 251, y + 26, f"自车速度 {speed:4.1f} m/s", 23)
        txt(d, 503, y + 26, f"当前制动 {row['cmd'][0] * 25:3.0f}%", 23)
        if cross:
            msg = (
                "自车尚未制动"
                if first is None or k < first
                else f"开始制动 {first * 0.05:.2f} s"
            )
        else:
            gap = row["x"][2] - row["x"][3] - length
            msg = (
                f"R-T 纵向净距 {max(0, gap):.2f} m"
                if "RT" not in self.events or self.events["RT"] > k
                else "R-T 已发生接触"
            )
        txt(d, 721, y + 26, msg, 23)
        recent = [(ev, j) for ev, j in self.events.items() if j <= k]
        msg = "尚无接触" if k < 200 else "全程未接触"
        if recent:
            ev, j = recent[-1]
            msg = f"{ev[0]}-{ev[1]} 接触于 {j * 0.05:.2f} s"
        txt(d, W - 22, y + 26, msg, 23, event_col if recent else bands[1], True, "rm")


movies = [Film(m) for m in modes]


def headline(k):
    if cross:
        if k < 12:
            return (
                "横向车流穿过前方路口。两组中，后车 R 与尾车 T 均按各自的跟驰规则响应。"
            )
        if k < 77:
            return "下排自车 E 提前减速，让横穿车 F 先行。上排自车滑行进入路口。"
        if k < 102:
            return "上排自车 E 撞上横穿车 F，后车 R 正在接近。下排自车在路口前减速。"
        if k < 127:
            return "上排后车 R 追尾自车 E，尾车 T 仍在接近。下排横穿车 F 已驶过冲突点。"
        return "上排先后有三对车辆接触。下排自车减速后通过路口。此例去掉 P 也可避撞。"
    t0, t1 = [m.onset[0] for m in movies]
    if case == "queue" and k < 30:
        return "自车 E 跟随前车 F 行驶，后车 R 跟随 E，尾车 T 跟随 R。只有 E 接收规划器指令。"
    if case == "merge" and k < 45:
        return "绿车 F 从相邻车道并入。两组的并线轨迹和制动时刻相同。"
    if k < t1:
        return "前车 F 减速后，自车 E 如何制动，会影响后车 R 和尾车 T 的跟驰间距。"
    if k < t0:
        return "下排自车 E 已开始制动。上排自车仍在滑行。"
    if k < movies[0].events["RT"]:
        return f"下排自车早 {(t0 - t1) * 0.05:.2f} s 制动。后车 R 先响应，尾车 T 再跟随 R 减速。"
    return f"两组自车均未接触。下排自车提前 {(t0 - t1) * 0.05:.2f} s 制动，使后车与尾车之间保留了停车间距。"


def render(k):
    image = Image.new("RGB", (W, H), ink)
    d = ImageDraw.Draw(image)
    txt(d, 22, 34, title, 30, "white", True)
    txt(d, 676, 34, "CARLA 0.9.15  /  Town10HD  /  六车闭环", 22, "#c2d8e1")
    txt(d, W - 22, 34, f"t = {k * 0.05:5.2f} s", 27, "#ffdb79", True, "rm")
    d.rectangle((0, 67, W, 71), "#3f5969")
    d.rectangle((0, 67, max(0, int(k / 200 * W)), 71), "#ffdb79")
    for idx, m in enumerate(movies):
        y = 72 + idx * (h + 52)
        m.band(d, y, k, idx)
        image.paste(m.scene(k, idx), (0, y + 52))
    txt(d, W // 2, H - 33, headline(k), 24, "white", False, "mm")
    return image


if a.preview is not None:
    render(a.preview).save(f"{case}_{a.preview}.png")
else:
    mp4 = str(D / (case + ".mp4"))
    pipe = sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "12.5",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            mp4,
        ],
        stdin=sp.PIPE,
    )
    for k in range(201):
        img = render(k)
        if k == movies[0].events["RT"]:
            img.save(D / (case + ".png"))
        reps = (
            1
            + 6 * (k == 0)
            + 11 * (k in movies[0].events.values())
            + 7 * (k == movies[1].onset[0])
            + 13 * (k == 200)
        )
        buf = img.tobytes()
        for _ in range(reps):
            pipe.stdin.write(buf)
    pipe.stdin.close()
    assert pipe.wait() == 0
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-i",
            mp4,
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            "fps=10,scale=1000:-2:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
            "-loop",
            "0",
            str(D / (case + ".gif")),
        ],
        check=True,
    )

for film in movies:
    if film.raw is None:
        assert film.dec.wait() == 0
