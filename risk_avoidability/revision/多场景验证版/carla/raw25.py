import numpy as np, json, gzip, os, shutil, subprocess
from pathlib import Path

d = Path(os.environ["D"])
src = Path(os.environ["T"]) / "film"
target = d / "logs"
target.mkdir(exist_ok=True)
for s in sorted(src.glob("*/")):
    if not s.is_dir():
        continue
    for p in sorted(s.glob("*.bgra")):
        m = p.stem
        o = json.load(gzip.open(p.with_suffix(".json.gz")))
        c = o["camera"]
        a = np.memmap(
            p, mode="r", dtype="u1", shape=(len(o["log"]), c["height"], c["width"], 4)
        )
        assert a.shape[0] == 201
        key = s.name + "_" + m
        shutil.copy(p.with_suffix(".json.gz"), target / (key + ".json.gz"))
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgra",
                "-s",
                "%dx%d" % (c["width"], c["height"]),
                "-r",
                "20",
                "-i",
                str(p),
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "2",
                "-preset",
                "fast",
                "-crf",
                "15",
                "-movflags",
                "+faststart",
                str(target / (key + ".mp4")),
            ],
            check=True,
        )
        print(key, flush=True)
