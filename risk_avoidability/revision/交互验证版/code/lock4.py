from pathlib import Path
import json,hashlib,sys
files=sys.argv[2:]
d={Path(f).name:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
p=Path(sys.argv[1])
if p.exists():assert d==json.loads(p.read_text())
else:p.write_text(json.dumps(d,indent=1))
