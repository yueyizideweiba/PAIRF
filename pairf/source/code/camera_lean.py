"""Create the two paper triptychs and matched CARLA camera clips.

Run from the release directory with python -B code/camera_lean.py.
PAIR_FILM may point to a new capture tree containing BGRA + sensor records.
PAIR_LOGS may be a directory of evaluation logs or a ZIP of the same tree.
"""

from pathlib import Path
from functools import lru_cache
from zipfile import ZipFile
import base64
import gzip
import json
import math
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import shapely

root = Path(__file__).resolve().parents[1]
closed = root / "closed"
sys.path.insert(0, str(closed))
from check import footprint  # noqa: E402

cam = closed / "lean/camera"
src = Path(os.getenv("PAIR_FILM", cam)).resolve()
logs = Path(os.getenv("PAIR_LOGS", closed / "lean/logs.zip"))
out = root / "演示"
cv2.setNumThreads(1)

# First executed control difference, first sensor impact, reference policy,
# readable policy label, print output stem. All three cases use the first batch.
cases = {
    "middle7": (25, 97, "joint", "主冲突优先", "middle7"),
    "merge0": (55, 85, "joint", "主冲突优先", "sequence"),
    "left6": (45, 66, "no_gap", "去间距检查", "junction"),
}


@lru_cache(None)
def font(size):
    return ImageFont.truetype(
        os.getenv("SONGTI", str(Path.home() / ".fonts/simsun.ttc")), size
    )


def text(d, xy, label, size=29, color="#101a1c", sw=0):
    d.text(
        tuple(int(x) for x in xy),
        label,
        fill=color,
        font=font(size),
        anchor="mm",
        stroke_width=sw,
        stroke_fill="white",
    )


def line(d, pts, c, w=4):
    pts = [tuple(int(x) for x in xy) for xy in pts]
    d.line(pts, "white", width=w + 2, joint="curve")
    d.line(pts, c, width=w, joint="curve")


def proj(z):
    # CARLA camera yaw 0, pitch -90 degrees. Project vehicle roof centroids.
    states = np.array([t["xyz"] for t in z["log"]])
    c = z["camera"]
    box = np.asarray(z["boxes"])
    roof = states[..., 2] + box[:, 2] + box[:, 5]
    f = c["width"] / 2 / math.tan(math.radians(c["fov"]) / 2) / (c["z"] - roof)
    return np.stack(
        [
            c["width"] / 2 + (states[..., 1] - c["y"]) * f,
            c["height"] / 2 - (states[..., 0] - c["x"]) * f,
        ],
        -1,
    )


def eval_record(name, mode):
    path = Path("runs") / name / (mode + ".json.gz")
    if mode == "joint":
        payload = (closed / path).read_bytes()
    elif logs.is_dir():
        payload = (logs / path).read_bytes()
    else:
        with ZipFile(logs) as archive:
            payload = archive.read(path.as_posix())
    return json.loads(gzip.decompress(payload))


def first(z):
    base = z["log"][0]["frame"]
    return min(
        [(f - base, "".join(sorted([a, b]))) for f, a, b, _ in z["collisions"]]
        or [(136, "")]
    )


def check(name, mode):
    stamp = src / name
    a = json.loads(gzip.decompress((stamp / (mode + ".json.gz")).read_bytes()))
    b = eval_record(name, mode)
    assert a["spec"] == b["spec"] and a["boxes"] == b["boxes"]
    for record in [a, b]:
        assert record["mode"] == mode and list(record["actors"].values()) == list(
            "EXYABC"
        )
        assert [r["step"] for r in record["log"]] == list(range(136))
    impact, pair = first(a)
    assert (
        first(a)
        == first(b)
        == ((136, "") if mode == "lean" else (cases[name][1], "EY"))
    )
    # A second run with RGB enabled may differ after physical impact. Verify
    # every displayed trajectory up to impact and every pre-impact action.
    for x, y in zip(a["log"][:impact], b["log"][:impact]):
        assert x["cmd"] == y["cmd"] and x["steer"] == y["steer"]
        assert all(
            x["info"].get(k) == y["info"].get(k)
            for k in ("k", "target", "span", "brake")
        )

    def xyz(data):
        return np.array([r["xyz"] for r in data["log"]])

    delta = np.linalg.norm(xyz(a)[..., :2] - xyz(b)[..., :2], axis=2)
    assert delta[:impact].max() < 1.0e-6 and delta[: impact + 1].max() < 0.04
    print(
        name,
        mode,
        "first impact frame",
        impact,
        pair,
        "max XY error in metres before / through / overall",
        delta[:impact].max(),
        delta[: impact + 1].max(),
        delta.max(),
        flush=True,
    )
    indices = json.loads((stamp / (mode + ".frames.json")).read_text())
    assert indices == list(range(136))
    assert a["camera"]["width"] == a["camera"]["height"] == 920
    dest = cam / name
    dest.mkdir(exist_ok=True, parents=True)
    if src != cam:
        for ext in ["json.gz", "frames.json"]:
            shutil.copy2(stamp / (mode + "." + ext), dest)
    raw = stamp / (mode + ".bgra")
    movie = dest / (mode + ".mp4")
    if raw.exists():
        assert raw.stat().st_size == 136 * 920 * 920 * 4
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-f",
                "rawvideo",
                "-pixel_format",
                "bgra",
                "-video_size",
                "920x920",
                "-framerate",
                "20",
                "-i",
                str(raw),
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "13",
                str(movie),
            ],
            check=True,
        )
    cap = cv2.VideoCapture(str(movie), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - 20.0) < 1e-6
    rows = []
    for _ in indices:
        ok, x = cap.read()
        assert ok and x.shape == (920, 920, 3)
        rows.append(x)
    assert not cap.read()[0]
    cap.release()
    poly = footprint(xyz(b), b["boxes"])
    gaps = shapely.distance(poly[:, 0, None], poly[:, 1:3])
    print(
        name,
        mode,
        "E-X, E-Y planar box gaps in metres at comparison / full minimum",
        gaps[cases[name][1]],
        gaps.min(0),
        flush=True,
    )
    return (a, proj(a), rows, gaps)


def panel(vid, t, center, scale, w, h, n, static=False):
    z, p, raw, gaps = vid
    M = np.c_[np.eye(2) * scale, [w / 2, h / 2] - scale * np.asarray(center)]
    assert min(center[0] - w / 2 / scale, center[1] - h / 2 / scale) > -1
    assert max(center[0] + w / 2 / scale, center[1] + h / 2 / scale) < 921
    img = Image.fromarray(
        cv2.cvtColor(
            cv2.warpAffine(raw[t], M, (w, h), flags=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB
        )
    )
    loc = (p - center) * scale + np.array([w / 2, h / 2])
    d = ImageDraw.Draw(img)
    names = ["自车 E", "X", "Y", "A", "B", "C"]
    colors = ["#9f5400", "#922629", "#073975", "#00564c", "#393e43", "#324962"]
    c = z["camera"]
    r = (
        2.42
        * (c["width"] / 2 / math.tan(math.radians(c["fov"]) / 2))
        / (c["z"] - 1.5)
        * scale
    )
    for i in (0, 1, 2):
        idx = slice(max(t - 36, 0), t + 1)
        v = loc[idx, i]
        if not len(v):
            continue
        mask = np.ones(len(v), bool)
        if n == "left6":
            # The southern image area below the bridge parapet occludes
            # the road beneath. Do not superimpose a trail on the deck.
            mask &= p[idx, i, 1] < 674
        for xy in loc[t]:
            mask &= np.linalg.norm(v - xy, axis=1) > 1.13 * r
        ids = np.where(mask)[0]
        for seq in np.split(ids, np.where(np.diff(ids) > 1)[0] + 1):
            if len(seq) > 1:
                line(d, v[seq], colors[i], 5 if static else 3)
    fsize = 45 if static else 24
    occ = []
    for i in [0, 2, 1, 3, 4, 5]:
        xy = loc[t, i]
        if n == "left6" and p[t, i, 1] >= 674:
            continue
        if (xy < 0).any() or xy[0] > w or xy[1] > h:
            continue
        if i == 0:
            side = 1 if n != "merge0" else -1
        elif i == 2:
            side = -1 if n != "merge0" else 1
        elif i == 1:
            side = -1 if n == "merge0" else 1
        else:
            side = 1 if xy[0] > w / 2 else -1
        half = (1.56 if i == 0 else 0.45) * fsize
        opts = []
        for sign in [side, -side]:
            for delta in [0, -0.55, 0.55, -1.1, 1.1, -1.75, 1.75]:
                point = np.clip(
                    xy + [sign * (half + 0.99 * r), delta * r],
                    [half + 5, fsize * 0.61],
                    [w - half - 5, h - 0.61 * fsize],
                )
                gap = np.abs(loc[t] - point)
                score = (
                    1000
                    * np.sum(
                        (gap[:, 0] < half + 0.59 * r)
                        & (gap[:, 1] < 0.56 * fsize + 1.06 * r)
                    )
                    + abs(delta)
                    + 0.4 * (sign != side)
                )
                end = point - [sign * half, 0]
                gg = np.min(
                    np.linalg.norm(
                        (
                            np.linspace(0.12, 0.94, 15)[:, None, None]
                            * (end - xy)[None, None, :]
                            + xy
                            - loc[t]
                        )[:, np.arange(6) != i],
                        axis=2,
                    )
                )
                score += 20 * (gg < 0.83 * r) + 35 * (abs(end[0] - xy[0]) < 0.6 * r)
                for xx, yy, hh in occ:
                    score += 1000 * (
                        abs(xx - point[0]) < hh + half
                        and abs(yy - point[1]) < 1.25 * fsize
                    )
                opts.append((score, point, end))
        _, mark, end = min(opts, key=lambda x: x[0])
        occ.append((*mark, half))
        dr = end - xy
        if np.linalg.norm(dr) > 0.58 * r:
            line(
                d,
                [xy + dr * min(0.96, 0.54 * r / np.linalg.norm(dr)), end],
                colors[i],
                3 if static else 2,
            )
        text(d, mark, names[i], fsize, colors[i], 4 if static else 2)
    if n == "left6" and t < 23:
        text(d, (w // 2, h - 35), "E、Y 从高架桥下驶出", 24, sw=2)
    if not static and loc[t, 0, 1] < 0:
        text(d, (w // 2, h - 35), "自车 E 驶出相机视野", 24, sw=2)
    return img


def crop(pts, w, h, upper, shift=0):
    # Match the crop and scale for both policies at the comparison time.
    lo, hi = pts.min(0), pts.max(0)
    scale = min(
        upper, (w - 230) / max(1.0, hi[0] - lo[0]), (h - 170) / max(1.0, hi[1] - lo[1])
    )
    center = (lo + hi) / 2 + [0, shift]
    half = np.array([w, h]) / (2 * scale)
    center = np.clip(center, half, 919 - half)
    return center, scale


def stills(name, vids):
    t0, stop, _, ref_label, stem = cases[name]
    left, right = vids
    w, h = 830, 770
    img = Image.new("RGB", (3 * w + 36, h + 87), "white")
    d = ImageDraw.Draw(img)
    generation = left[0]["camera"]["z"]
    ratio = generation / {"middle7": 59, "merge0": 57, "left6": 51}[name]
    first_view = crop(left[1][t0, :3], w, h, 2.45 * ratio)
    comparison = crop(
        np.vstack([v[1][stop, :3] for v in vids]),
        w,
        h,
        3.0 * ratio,
        0 if name == "middle7" else 20,
    )
    labels = [
        f"(a) 首次决策分歧　{t0 / 20:.2f} s",
        f"(b) {ref_label}　{stop / 20:.2f} s　E–Y 接触",
        f"(c) {'保留间距检查' if name == 'left6' else '本文方法'}　{stop / 20:.2f} s　E–Y {right[3][stop, 1]:.2f} m",
    ]
    for j, (v, t, view) in enumerate(
        [(left, t0, first_view), (left, stop, comparison), (right, stop, comparison)]
    ):
        im = panel(v, t, *view, w, h, name, True)
        x = j * (w + 18)
        img.paste(im, (x, 0))
        assert font(44).getlength(labels[j]) < w - 10
        text(d, (x + w / 2, h + 47), labels[j], 44)
    path = out / stem if stem == "middle7" else root / "figures" / stem
    img.save(path.with_suffix(".png"), dpi=(380, 380))
    img.save(path.with_suffix(".pdf"), resolution=380.0)
    payload = base64.b64encode(path.with_suffix(".png").read_bytes()).decode()
    path.with_suffix(".svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{img.width}" height="{img.height}">'
        f'<image width="{img.width}" height="{img.height}" xlink:href="data:image/png;base64,{payload}"/></svg>'
    )


def video(name, vids):
    t0, stop, _, ref_label, _ = cases[name]
    fp = out / (name + ".mp4")
    w, h = 446, 524
    camera = vids[0][0]["camera"]
    # Keep a common metric scale and show both cars at a given time under
    # the same world-to-image transform, even when the two runs diverge.
    scale = camera["z"] * math.tan(math.radians(camera["fov"]) / 2) * 0.027
    half = np.array([w, h]) / (2 * scale)
    horizon = np.array([v[1] for v in vids])
    frames = horizon[:, : stop + 1, 0]
    centers = frames.mean(0)
    centers[:, 0] = centers[0, 0]
    centers = np.vstack(
        [centers, centers[-1] + horizon[1, stop + 1 :, 0] - horizon[1, stop, 0]]
    )
    centers = np.clip(centers, half, 919 - half)
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "900x650",
            "-framerate",
            "20",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(fp),
        ],
        stdin=subprocess.PIPE,
    )
    for t in range(136):
        frame = Image.new("RGB", (900, 650), "white")
        d = ImageDraw.Draw(frame)
        for j, v in enumerate(vids):
            frame_id = min(t, stop) if j == 0 else t
            im = panel(v, frame_id, centers[frame_id], scale, w, h, name)
            x = 454 * j
            frame.paste(im, (x, 45))
            label = ["(a) " + ref_label, "(b) 保留间距检查" if name == "left6" else "(b) 本文方法"][j]
            text(d, (x + 223, 22), label + f"　{frame_id / 20:.2f} s", 25)
            row = v[0]["log"][min(frame_id, 134) // 5 * 5]["info"]
            turn = (
                "原车道"
                if not row["target"]
                else "目标左道"
                if row["target"] < 0
                else "目标右道"
            )
            if j == 0 and t >= stop:
                text(d, (x + 223, 590), "E 与 Y 首次接触", 24, "#811b20")
                text(d, (x + 223, 628), "画面停在接触帧", 22)
            else:
                note = f"{turn}　制动档 {row['brake']:.1f} m/s²"
                text(d, (x + 223, 590), note, 24)
                gap = v[3][frame_id, 1]
                speed = v[0]["log"][frame_id]["v"][0]
                text(
                    d,
                    (x + 223, 628),
                    f"E 车速 {speed:.1f} m/s　E–Y 净距 {gap:.2f} m",
                    22,
                )
        enc.stdin.write(frame.tobytes())
        if t in (t0, stop):
            frame.save(
                out / (name + ("_impact" if t == stop else "_decision") + ".png")
            )
    for _ in range(23):
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-threads",
            "1",
            "-filter_complex_threads",
            "1",
            "-i",
            str(fp),
            "-filter_complex",
            "[0:v]fps=10,split[x][y];[x]palettegen=stats_mode=diff:max_colors=192[pal];[y][pal]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            "-loop",
            "0",
            str(fp.with_suffix(".gif")),
        ],
        check=True,
    )
    with Image.open(fp.with_suffix(".gif")) as gif:
        assert gif.size == (900, 650) and gif.n_frames == 80


def make(name):
    out.mkdir(exist_ok=True)
    t0, stop, ref, *_ = cases[name]
    vids = [check(name, m) for m in [ref, "lean"]]
    x, y = [v[0]["log"] for v in vids]

    def ctl(s):
        return (s["cmd"][0], s["steer"][0])

    assert next(i for i in range(135) if ctl(x[i]) != ctl(y[i])) == t0
    assert all(x[i]["xyz"] == y[i]["xyz"] for i in range(t0 + 1))
    assert vids[0][0]["camera"] == vids[1][0]["camera"]
    stills(name, vids)
    video(name, vids)


if __name__ == "__main__":
    for n in sys.argv[1:] or cases:
        make(n)
