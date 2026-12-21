"""Timed overlays on CARLA RGB video. Never interpolate vehicle coordinates."""

import argparse
import gzip
import json
import subprocess
import os
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageFont, ImageDraw
import numpy as np
import cv2

ids = "ERTABCDFG"
colors = [
    "#ffe066",
    "#74c1ff",
    "#ff8576",
    "#89eeb4",
    "#ffffff",
    "#74d5dd",
    "#e0e2ef",
    "#fec8ff",
    "#ffd2b6",
]
ink = "#142c42"
burn = "#953516"
safe = "#006959"
white = "#ffffff"
notes = {
    "left": (
        "十字路口｜左转车队与双车道对向来车",
        "去除新增风险项 P",
        "尾车 T 与直行车 B 侧撞",
        "自车提前让行，后车留在冲突区外",
        167,
        "noP",
    ),
    "fork": (
        "丁字路口｜对向左转横切与连续追尾",
        "沿原路线滑行",
        "自车受阻，后车依次追尾",
        "自车提前减速，让左转车 A 通过",
        147,
        "coast",
    ),
    "weave": (
        "右转并流｜后车与直行车辆侧向冲突",
        "沿原路线滑行",
        "自车通过，后车 R 与直行车 B 侧撞",
        "自车延后并流，后车留出通道",
        103,
        "coast",
    ),
}


@lru_cache(None)
def face(sz):
    return ImageFont.truetype(os.environ.get("SIMSUN", "/usr/local/share/fonts/simsun.ttc"), sz)


def text(d, xy, s, sz, col=ink, anchor="lm", bold=False):
    d.text(
        xy,
        s,
        fill=col,
        font=face(sz),
        anchor=anchor,
        stroke_width=int(bold),
        stroke_fill=col,
    )


def boxdraw(d, xy, s, z, col, bg=ink, bold=True):
    x, y = xy
    f = face(z)
    w = f.getlength(s) + 12
    h = z + 6
    d.rounded_rectangle(
        (x - w / 2, y - h / 2, x + w / 2, y + h / 2),
        radius=4,
        fill=bg,
        outline=col,
        width=1,
    )
    text(d, xy, s, z, col, "mm", bold)


def key(row):
    fr, i, j, h = row
    return "".join(sorted([i, j]))


class Clip:
    def __init__(self, scene, mode, d):
        self.path = d / "logs" / (scene + "_" + mode)
        self.scene = scene
        self.mode = mode
        o = json.load(gzip.open(str(self.path) + ".json.gz"))
        self.rows = o["log"]
        self.cmd = np.array([r["cmd"] for r in self.rows])
        self.speed = np.array([r["v"] for r in self.rows])
        self.events = {
            key(v): v[0] - self.rows[0]["frame"] for v in o["collisions"][::-1]
        }
        c = o["camera"]
        # Rear projection through the camera's calibrated focal length onto the roof height.
        assert c["fov"] == 90.0
        self.xy = (
            np.array([r["xyz"] for r in self.rows])[:, :, :2] - [c["x"], c["y"]]
        ) * c["width"] * 0.5 / (c["z"] - 1.32) + [c["width"] / 2, c["height"] / 2]
        self.movie = cv2.VideoCapture(str(self.path) + ".mp4")
        self.frame = -1

    def frame_at(self, k):
        if k < self.frame:
            self.movie.set(cv2.CAP_PROP_POS_FRAMES, k)
            self.frame = k - 1
        while self.frame < k:
            ok, x = self.movie.read()
            assert ok
            self.im = Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
            self.frame += 1
        return self.im

    def draw(self, frame, rect, width, height, sz, static=False):
        x0, y0, x1, y1 = rect
        ratio = width / (x1 - x0)
        assert abs((y1 - y0) * ratio - height) < 2
        im = (
            self.frame_at(frame)
            .crop(rect)
            .resize((width, height), Image.Resampling.LANCZOS)
        )
        backup = im.copy()
        d = ImageDraw.Draw(im)
        points = (self.xy - [x0, y0]) * ratio
        pts = points[frame]
        lim = 36 * ratio
        markers = {"left": "ERTAB", "fork": "ERTA", "weave": "ERTAB"}[self.scene]
        for i, p in enumerate(pts):
            if ids[i] not in markers:
                continue
            path = points[max(0, frame - 35) : frame + 1, i]
            line = [tuple(x) for x in path if np.linalg.norm(p - x) > lim]
            if len(line) > 1:
                d.line(line, fill=ink, width=max(3, sz // 5), joint="curve")
                d.line(line, fill=colors[i], width=max(2, sz // 9), joint="curve")
        mask = Image.new("L", im.size, 0)
        md = ImageDraw.Draw(mask)
        for j, (x, y) in enumerate(pts):
            h = np.deg2rad(self.rows[frame]["xyz"][j][3])
            cs, sn = np.cos(h), np.sin(h)
            md.polygon(
                [
                    (x + ratio * (cs * u - sn * v), y + ratio * (sn * u + cs * v))
                    for u, v in [(-37, -17), (37, -17), (37, 17), (-37, 17)]
                ],
                fill=255,
            )
        im.paste(backup, mask=mask)
        for pair, k in self.events.items():
            if not 0 <= frame - k <= 18:
                continue
            a, b = [ids.index(u) for u in pair]
            u, v = (pts[a] + pts[b]) / 2
            r = ratio * 68
            for j, col in [(3, white), (0, "#c12515")]:
                rr = r + j
                d.ellipse(
                    (u - rr, v - rr, u + rr, v + rr), outline=col, width=max(3, sz // 6)
                )
        taken = []
        for label in markers:
            i = ids.index(label)
            p = pts[i]
            x, y = p
            if min(x, width - x, y, height - y) < 7:
                continue
            labeltext = "E" if i == 0 else label
            offsets = {
                "left": [(0.1, -1), (0, -1), (0, -1), (0.9, 0.84), (-0.55, 1)],
                "fork": [(0, -1), (0, -1), (0, -1), (0.85, -0.8)],
                "weave": [(-1, 0.85), (-0.25, -1), (0, -1), (1, 0), (-1, 0)],
            }[self.scene]
            if self.scene == "left" and frame < 72:
                offsets = [(-0.5, -1), (0, 1), (0, -1), (0.7, -1), (0.4, 1)]
            elif self.scene == "left" and frame > 110 and self.mode == "noP":
                offsets = [(-1, 0), (-1, 0), (-1, -0.7), (0.65, -1), (-0.8, 0.8)]
            elif self.scene == "left" and frame > 108 and self.mode == "full":
                offsets = [(-0.9, -0.9), (0, -1), (0, -1), (0.72, 0.75), (-0.75, 0.94)]
            if self.scene == "weave" and frame > 72:
                offsets = [(-1, 0.75), (-0.3, -1), (0, -1), (1, 0), (0.3, 1.0)]
            choices = [
                offsets[i],
                (0, -1),
                (-1, 0),
                (1, 0),
                (0, 1),
                (-0.9, -0.9),
                (0.9, -0.9),
                (0.9, 0.9),
                (-0.9, 0.9),
            ]
            for dx, dy in choices:
                a = x + dx * (lim + sz * 0.83)
                b = y + dy * (lim + sz * 0.83)
                if min(a, width - a, b, height - b) < sz * 0.74:
                    continue
                if any(np.linalg.norm([a - g, b - h]) < sz * 1.32 for g, h in taken):
                    continue
                if any(np.linalg.norm([a - g, b - h]) < lim + 0.4 * sz for g, h in pts):
                    continue
                break
            else:
                continue
            taken.append((a, b))
            u = x + (a - x) * 0.4
            v = y + (b - y) * 0.4
            d.line((u, v, a, b), fill=ink, width=max(3, sz // 8))
            d.line((u, v, a, b), fill=colors[i], width=max(1, sz // 14))
            boxdraw(d, (a, b), labeltext, sz, colors[i])
        return im


def paper(d):
    tw, th = 882, 588
    sheet = Image.new("RGB", (tw * 3 + 24, th * 2 + 96), white)
    g = ImageDraw.Draw(sheet)
    cases = [
        (40, (78, 135, 1401, 1017), "（a）接近路口　2.00 s"),
        (110, (338, 315, 1220, 903), "（b）左转让行　5.50 s"),
        (167, (333, 468, 1299, 1112), "（c）侧向交汇　8.35 s"),
    ]
    for row, mode in enumerate(["noP", "full"]):
        clip = Clip("left", mode, d)
        for i, (fr, r, s) in enumerate(cases):
            x = i * (tw + 12)
            y = row * (th + 12)
            im = clip.draw(fr, r, tw, th, 40, True)
            a = ImageDraw.Draw(im)
            if i == 0:
                name = "去掉 P" if row == 0 else "计入 P"
                band = burn if not row else safe
                a.rectangle((0, 0, 200, 68), fill=band)
                text(a, (100, 34), name, 45, white, "mm", True)
                a.rectangle((tw - 360, th - 69, tw, th), fill=ink)
                text(
                    a,
                    (tw - 180, th - 36),
                    "自车 %.1f m/s" % clip.speed[fr, 0],
                    42,
                    white,
                    "mm",
                    True,
                )
            if i == 2:
                t = "T 与 B 接触" if not row else "T 未进入交汇区"
                a.rectangle((tw - 326, th - 69, tw, th), fill=burn if not row else safe)
                text(a, (tw - 163, th - 36), t, 42, white, "mm", True)
            sheet.paste(im, (x, y))
            if not row:
                text(g, (x + tw / 2, th * 2 + 49), s, 51, ink, "mm", True)
    sheet.save(d / "fig10.png", dpi=(400, 400))


def render(d, scene, preview=False):
    title, base, last, result, ev, mode = notes[scene]
    clips = [Clip(scene, k, d) for k in [mode, "full"]]
    W, H = 1700, 958
    cw, ch = 840, 664

    def make(t):
        s = Image.new("RGB", (W, H), "#f6f8f9")
        g = ImageDraw.Draw(s)
        g.rectangle((0, 0, W, 74), fill=ink)
        text(g, (22, 36), title, 34, white, "lm", True)
        text(
            g,
            (W - 24, 36),
            "CARLA 0.9.15    %.2f s" % (t * 0.05),
            31,
            white,
            "rm",
            True,
        )
        for idx, clip in enumerate(clips):
            x = idx * 860
            tag = base if not idx else "自车滚动避撞  ·  PAIRF"
            col = safe if idx else burn
            g.rectangle((x, 84, x + cw, 143), fill=col)
            text(g, (x + 18, 113), tag, 29, white, "lm", True)
            text(
                g,
                (x + cw - 18, 113),
                "自车速度  %.1f m/s" % clip.speed[t, 0],
                27,
                white,
                "rm",
            )
            im = clip.draw(t, (0, 0, 1560, 1232), cw, ch, 22)
            s.paste(im, (x, 144))
            txt = {
                ("left", 0): "自车先行，后车随行左转",
                ("left", 1): "自车让行，后车依次减速",
                ("fork", 0): "左转车 A 横切自车行驶路线",
                ("fork", 1): "自车减速等待左转车通过",
                ("weave", 0): "自车右转进入 B 所在车道",
                ("weave", 1): "自车减速，延后右转并流",
            }[(scene, idx)]
            if t >= ev:
                txt = result if idx else last
            if not idx and clip.events:
                es = [(v, k) for k, v in clip.events.items() if t >= v]
                if es:
                    tm, key = max(es)
                    txt = "%.2f s　%s 与 %s 接触" % (tm * 0.05, key[0], key[1])
                    if scene == "fork" and t >= 147:
                        txt = "7.35 s　R 与 T 接触，累计三对"
            text(g, (x + cw // 2, 844), txt, 28, col, "mm", True)
        g.line((12, 879, W - 12, 879), fill="#b6c5ca", width=2)
        roles = {
            "left": [
                ("E", "自车"),
                ("R", "后车"),
                ("T", "尾车"),
                ("A", "内侧直行"),
                ("B", "外侧直行"),
            ],
            "fork": [("E", "自车"), ("R", "后车"), ("T", "尾车"), ("A", "对向左转")],
            "weave": [
                ("E", "自车"),
                ("R", "后车"),
                ("T", "尾车"),
                ("A", "内侧直行"),
                ("B", "外侧直行"),
            ],
        }[scene]
        x = 40
        for v, k in roles:
            boxdraw(g, (x, 916), v, 24, colors[ids.index(v)])
            text(g, (x + 27, 916), k, 26)
            x += 175 if len(k) == 2 else 236
        text(g, (W - 20, 916), "短线为已行轨迹　红圈为传感器接触", 26, ink, "rm")
        g.rectangle((0, H - 7, t * W / 200, H), fill=safe)
        return s

    if preview:
        make(ev).save(d / (scene + ".png"))
        return
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "%dx%d" % (W, H),
            "-r",
            "20",
            "-pix_fmt",
            "rgb24",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(d / (scene + ".mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    for t in range(201):
        im = make(t)
        if t == ev:
            im.save(d / (scene + ".png"))
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-i",
            str(d / (scene + ".mp4")),
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            "fps=10,scale=1080:-2:flags=lanczos,split[m][s];[m]palettegen=stats_mode=diff[p];[s][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            "-loop",
            "0",
            str(d / (scene + ".gif")),
        ],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scene", nargs="+")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    for scene in a.scene:
        if scene == "fig10":
            paper(a.root)
        else:
            render(a.root, scene, a.preview)
