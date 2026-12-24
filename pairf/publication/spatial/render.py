"""Render the two spatial panels on locally licensed LevelX backgrounds."""

import os
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import cv2, numpy as np
from pathlib import Path
from functools import lru_cache

D = Path(os.environ.get("PAIRF_SPATIAL", "spatial"))
K = 3
ink = "#162a3c"
blue = "#14609a"
red = "#c24421"
teal = "#007c70"
grey = "#425c70"
rule = "#b7c8d0"
gold = "#ffcf42"
hot = "#ff583d"
ice = "#23dfff"
mint = "#8cdeba"


@lru_cache(None)
def font(sz, b=False):
    return ImageFont.truetype(str(Path.home() / ".fonts/simsun.ttc"), round(sz * K))


def pp(p):
    return tuple(round(x * K) for x in p)


def txt(im, x, y, s, sz=24, col=ink, b=False, anc="mm", stroke=0):
    ImageDraw.Draw(im).text(
        pp((x, y)),
        s,
        font=font(sz, b),
        fill=col,
        anchor=anc,
        stroke_width=round(stroke * K),
        stroke_fill="#102331",
    )


def line(im, pts, c=ink, w=1):
    ImageDraw.Draw(im).line(
        [pp(p) for p in pts], fill=c, width=max(1, round(w * K)), joint="curve"
    )


def dot(im, x, y, r, co, ec=None, w=1):
    ImageDraw.Draw(im).ellipse(
        pp((x - r, y - r, x + r, y + r)), fill=co, outline=ec, width=round(w * K)
    )


def box(im, p, c, ec=None, w=1):
    ImageDraw.Draw(im).rectangle(pp(p), fill=c, outline=ec, width=round(w * K))


@lru_cache(None)
def sprite(c):
    im = Image.open(Path(os.environ.get("PAIRF_CARS", "cars")) / (c + ".png")).convert(
        "RGBA"
    )
    v = np.asarray(im)
    cont, _ = cv2.findContours(
        (v[:, :, :3].min(2) < 220).astype("uint8"),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    mask = np.zeros(v.shape[:2], "uint8")
    cv2.drawContours(mask, [max(cont, key=cv2.contourArea)], 0, 255, -1)
    im.putalpha(Image.fromarray(mask))
    return im.crop(im.getbbox()).transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def actor(im, x, y, a, col):
    yaw, w, l = a[2:5]
    W, H = pp((w * col[1], l * col[1]))
    if w < 1:
        dot(im, x, y, 6, "#f4f5ef", ink, 1.4)
        dot(im, x, y, 3, ink)
        return
    if l > 7:
        car = Image.new("RGBA", (H, W))
        dr = ImageDraw.Draw(car)
        cab = H - int(W * 0.84)
        dr.rounded_rectangle(
            (0, 0, cab - 3, W - 1), radius=4, fill="#eef3f5", outline=ink, width=3
        )
        dr.rectangle(
            (7, 7, cab - 11, W - 8), fill="#dbe5eb", outline="#8da4b6", width=2
        )
        for i in range(12, cab - 13, round(W * 0.19)):
            dr.line((i, 9, i, W - 10), fill="#f6fafc", width=3)
        dr.rounded_rectangle(
            (cab, 3, H - 1, W - 4), radius=8, fill="#ec965d", outline=ink, width=3
        )
        dr.rectangle((H - int(W * 0.32), 10, H - 9, W - 11), fill=ink)
    else:
        car = sprite(col[0]).resize((H, W), Image.Resampling.LANCZOS)
    car = car.rotate(
        90 - np.degrees(yaw), resample=Image.Resampling.BICUBIC, expand=True
    )
    mask = car.getchannel("A").filter(ImageFilter.MaxFilter(7))
    xy = (round(x * K - car.width / 2), round(y * K - car.height / 2))
    im.paste("white", xy, mask)
    im.paste(car, xy, car)


def panel(f, W, H, mid, width, mode):
    z = np.load(D / f"{f}.npz")
    st, ids, sc = z["st"], z["ids"], z["sc"]
    ds, r = ("inD", 15) if f == 6736 else ("rounD", 21)
    s = W / width
    cx, cy = st[0, :2] + mid

    def xy(p):
        return np.array([W / 2 + (p[0] - cx) * s, H / 2 - (p[1] - cy) * s])

    bg = Image.open(
        f"highD_inD_exiD_rounD/{ds}-dataset/data/{r:02}_background.png"
    ).convert("RGB")
    img = bg.transform(
        pp((W, H)),
        Image.Transform.AFFINE,
        (
            1 / (K * s * sc),
            0,
            (cx - W / 2 / s) / sc,
            0,
            1 / (K * s * sc),
            (-cy - H / 2 / s) / sc,
        ),
        Image.Resampling.BICUBIC,
    )
    img = ImageEnhance.Brightness(ImageEnhance.Color(img).enhance(0.28)).enhance(0.83)
    if mode >= 0:
        pred = z["res"][1:, mode - 1] > 0.5
        hit = z["hit"][1:]
        layer = Image.new("RGBA", img.size)
        for pt, y, q in zip(z["pts"][1:], hit, pred):
            x1, y1 = xy(pt)
            err = mode > 0 and y != q
            u = 0.4 * s * (0.46 if err else 0.37)
            co = (hot if y else ice) if err else (gold if y else mint)
            if not mode or err:
                box(layer, (x1 - u, y1 - u, x1 + u, y1 + u), co)
            else:
                dot(layer, x1, y1, u * 0.66, "#f1f0ec9a")
    else:
        t = 1.48
        ego = st[0].copy()
        ego[2] = np.arctan2(*ego[5:])
        ego[:2] += ego[5:] * t
        truck = st[2].copy()
        truck[:3] = z["gt"][1, 36]
        if mode == -2:
            for i in range(1, 6):
                st[i, :3] = z["gt"][i - 1, 36]
            st[0] = ego
        else:
            p1, p2 = xy(st[0]), xy(ego)
            line(img, [p1, p2], ink, 6)
            line(img, [p1, p2], gold, 3)
            u = (p2 - p1) / np.linalg.norm(p2 - p1)
            v = np.array([-u[1], u[0]])
            line(img, [p2 - 11 * u + 6 * v, p2, p2 - 11 * u - 6 * v], gold, 3.5)
    for a, id in zip(st, ids):
        x, y = xy(a)
        if id in (558, 560, 96):
            continue
        if mode >= 0 and id in [97, 556]:
            continue
        actor(
            img,
            x,
            y,
            a,
            ("gold" if id in [97, 556] else "green" if id in [95, 557] else "white", s),
        )
    if mode >= 0:
        img.paste(layer, (0, 0), layer)
        x, y = xy(st[0])
        u = z["R"][:, 0] * [1, -1]
        v = np.array([-u[1], u[0]])
        o = np.array([x, y])
        rect = [
            o + s * (st[0, 4] * i * u + st[0, 3] * j * v) / 2
            for i, j in [(-1, 1), (1, 1), (1, -1), (-1, -1), (-1, 1)]
        ]
        for color, w in [(ink, 4.6), ("white", 2.2)]:
            line(img, rect, color, w)
            line(img, [o - 10 * u, o + 10 * u], color, w)
            line(img, [o + 3 * u + 6 * v, o + 10 * u, o + 3 * u - 6 * v], color, w)
        offs = {
            97: (-63, -15),
            3: (26, -25),
            6: (25, 32),
            89: (-33, -29),
            95: (44, -16),
            556: (-44, -39),
            555: (67, 12),
            557: (48, 32),
            559: (-54, 5),
        }
    else:
        offs = {
            556: (-75, 12),
            555: ((32, -47) if mode == -1 else (1, 8)),
            557: (50, 12),
            559: (-42, -9),
        }
    for a, id in zip(st, ids):
        x, y = xy(a)
        if mode or id not in offs or not -8 < x < W or not 0 < y < H:
            continue
        dx, dy = offs[id]
        label = ("自车 " if id in [97, 556] else "行人 " if id == 89 else "") + str(id)
        p = np.array([x, y])
        v = np.array([dx, dy])
        end = p + v
        if id == 89:
            line(img, [(x, y - 7), (x - 8, y - 14)], "white", 1.4)
        if id != 555 and id != 89 and not (mode >= 0 and id in [97, 556]):
            for col, lw in [(ink, 3.4), ("white", 1.5)]:
                line(img, [p + 0.38 * v, p + 0.83 * v], col, lw)
        txt(img, *end, label, 24, "white", False, stroke=1.4)
    if mode == -2:
        import shapely as sh

        def ob(a):
            x, y, h, w, l = a[:5]
            u = np.array([np.sin(h), np.cos(h)]) * l / 2
            v = np.array([np.cos(h), -np.sin(h)]) * w / 2
            return sh.Polygon(
                [a[:2] + i * u + j * v for i, j in [(-1, -1), (-1, 1), (1, 1), (1, -1)]]
            )

        cp = ob(ego).intersection(ob(truck)).centroid
        x, y = xy([cp.x, cp.y])
        dot(img, x, y, 17, None, "white", 5)
        dot(img, x, y, 17, None, hot, 3)
        line(img, [(x + 15, y - 8), (x + 65, y - 43)], hot, 3)
        txt(img, x + 68, y - 45, "首次接触", 21, "white", True, "lm", 2)
    for col, lw in [(ink, 6), ("white", 3)]:
        line(
            img,
            [(18, H - 27), (18, H - 20), (18 + 4 * s, H - 20), (18 + 4 * s, H - 27)],
            col,
            lw,
        )
    txt(img, 26 + 4 * s, H - 23, "4 m", 23, "white", False, "lm", 1.6)
    return img


mint = "#a6e2ca"
gold = "#ffcf54"
hot = "#ff6540"
ice = "#32ddff"
W = 390
H = 354
im = Image.new("RGB", pp((1590, 821)), "white")
for j, (f, mid, width) in enumerate(
    [(6736, [-3.6, -7.8], 28.3), (21269, [3.2, -1.9], 25.7)]
):
    z = np.load(D / f"{f}.npz")
    a = z["res"][1:]
    g = z["hit"][1:]
    assert np.all((a[:, 1] > 0.5) == (a[:, 2] > 0.5))
    for k, (mode, title) in enumerate(
        zip(
            [0, 1, 2, 4],
            [
                "(a)  直行回放",
                "(b)  接触强度积分",
                "(c)  两种峰值法",
                "(d)  首次接触累计",
            ],
        )
    ):
        x = 400 * k
        y = 51 + 364 * j
        if not j:
            txt(im, x + W / 2, 23, title, 30, "#101b23")
        chip = panel(f, W, H, mid, width, mode)
        im.paste(chip, pp((x, y)))
for x, c, t in [
    (200, mint, "回放分离"),
    (486, gold, "回放接触"),
    (764, "#bbbdbd", "判定一致"),
    (1050, hot, "漏报"),
    (1272, ice, "误报"),
]:
    if x == 764:
        dot(im, x + 10, 799, 8, c, grey, 1)
    else:
        box(im, (x, 788, x + 21, 809), c, grey, 0.8)
    txt(im, x + 39, 798, t, 27, "#131d24", False, "lm")
im.save(D / "spatial.png", dpi=(690, 690))
