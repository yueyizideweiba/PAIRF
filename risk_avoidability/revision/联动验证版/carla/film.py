"""RGB readout pacing and camera pose for display; controls unchanged."""
from pathlib import Path
p=Path(__file__).with_name('carla21.py')
s=p.read_text().replace('24.,144.,29.','11.,145.9,47.').replace('pitch=-77','pitch=-80')
s=s.replace('            snap=w.get_snapshot()', '            time.sleep(.04)\n            snap=w.get_snapshot()')
s=s.replace('            with open(str(out/(mode+', '            print("camera",len(frames),"missing", [r["step"] for r in logs if r["frame"] not in frames])\n            with open(str(out/(mode+')
exec(compile(s,str(p),'exec'))
