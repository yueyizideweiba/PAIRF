"""Build the Figure 10 extension from the independently logged 18 s controller."""

import subprocess as sp
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
from show27 import Clip, ink, burn, safe, text, white, ids, colors, boxdraw, cv2

cv2.setNumThreads(1)
base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../release")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
clips = [Clip("left_lin", mode, base) for mode in ("noP", "full")]
for clip in clips:
    clip.scene = "left"
    assert len(clip.rows) == 361
assert np.array_equal(clips[0].rows[0]["xyz"], clips[1].rows[0]["xyz"])
assert clips[0].events == {"AT": 146} and not clips[1].events
assert clips[1].rows[280]["pos"][0] >= 40 and clips[1].rows[279]["pos"][0] < 40
shot = 146
W, H = 1700, 1012
cw, ch = 840, 664


def make(t):
    im = Image.new("RGB", (W, H), "#f6f8f9")
    g = ImageDraw.Draw(im)
    g.rectangle((0, 0, W, 74), fill=ink)
    text(g, (22, 36), "十字路口｜左转让行与车队恢复通行", 34, white, "lm", True)
    text(g, (W - 24, 36), "CARLA 0.9.15    %.2f s" % (t * 0.05), 31, white, "rm", True)
    for j, c in enumerate(clips):
        x = j * 860
        col = [burn, safe][j]
        g.rectangle((x, 84, x + cw, 143), fill=col)
        text(
            g,
            (x + 18, 113),
            ["去掉新增风险项 P", "计入新增风险项 P"][j],
            29,
            white,
            "lm",
            True,
        )
        text(
            g, (x + cw - 18, 113), "自车速度  %.1f m/s" % c.speed[t, 0], 27, white, "rm"
        )
        tile = c.draw(t, (0, 0, 1560, 1232), cw, ch, 22)
        im.paste(tile, (x, 144))
        if j:
            line = "自车提前制动，后车与尾车依次减速"
            if t >= 100:
                line = "自车停车，等待对向直行车通过"
            if t >= 144:
                line = "自车收到起步指令，尾车仍在等待"
            if t >= 167:
                line = "自车重新起步，尾车仍在入口外"
            if t >= 230:
                line = "对向车辆已通过，尾车开始跟进"
            if t >= 280:
                line = "14.00 s　自车通过路口，车队继续左转"
            if t >= 340:
                line = (
                    "18 秒内无车体接触"
                    if t == 360
                    else "自车与后车已驶过路口，尾车跟进"
                )
        else:
            line = (
                "自车先行，后车与尾车跟随左转"
                if t < shot
                else "7.30 s　尾车 T 与对向直行车 A 接触"
            )
        text(g, (x + cw // 2, 842), line, 27, col, "mm", True)
        for idx, (car, z) in enumerate([("E", 0), ("R", 1), ("T", 2)]):
            text(
                g,
                (x + 46 + 253 * idx, 892),
                car + "  %.1f m/s" % c.speed[t, z],
                26,
                ink,
                "lm",
                False,
            )
    g.line((12, 931, W - 12, 931), fill="#b6c5ca", width=2)
    x = 40
    for v, k in [
        ("E", "自车"),
        ("R", "后车"),
        ("T", "尾车"),
        ("A", "内侧直行"),
        ("B", "外侧直行"),
    ]:
        boxdraw(g, (x, 968), v, 24, colors[ids.index(v)])
        text(g, (x + 27, 968), k, 26)
        x += 175 if len(k) == 2 else 236
    text(g, (W - 20, 968), "短线为已行轨迹　红圈为传感器接触", 26, ink, "rm")
    g.rectangle((0, H - 7, t * W / 360, H), fill=safe)
    return im


enc = sp.Popen(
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
        str(out / "resume.mp4"),
    ],
    stdin=sp.PIPE,
)
for i in range(361):
    frame = make(i)
    if i == shot:
        frame.save(out / "resume.png")
    enc.stdin.write(frame.tobytes())
enc.stdin.close()
assert enc.wait() == 0
sp.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-threads",
        "2",
        "-i",
        str(out / "resume.mp4"),
        "-filter_complex_threads",
        "2",
        "-filter_complex",
        "fps=10,scale=1080:-2:flags=lanczos,split[m][s];[m]palettegen=stats_mode=diff[p];[s][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop",
        "0",
        str(out / "resume.gif"),
    ],
    check=True,
)
