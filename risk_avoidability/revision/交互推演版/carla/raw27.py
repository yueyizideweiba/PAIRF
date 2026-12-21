import sys
import json
import gzip
import subprocess
import shutil
from pathlib import Path

src = Path(sys.argv[1])
dest = Path(sys.argv[2]) / "logs"
dest.mkdir(exist_ok=True, parents=True)
for p in sorted(src.glob("*/*.json.gz")):
    tag = p.parent.name + "_" + p.name.split(".")[0]
    shutil.copy(p, dest / (tag + ".json.gz"))
    bg = p.with_suffix("").with_suffix(".bgra")
    if not bg.exists():
        continue
    o = json.load(gzip.open(p))
    c = o["camera"]
    assert bg.stat().st_size == len(o["log"]) * 4 * c["height"] * c["width"]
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
            str(bg),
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
            str(dest / (tag + ".mp4")),
        ],
        check=True,
    )
    print(tag, flush=True)
