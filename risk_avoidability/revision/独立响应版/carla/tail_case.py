"""Extend only the elapsed observation window for all left1 111 policies."""
import json
from pathlib import Path
x=json.load(open('test.json'))['left1'];x['steps']=560
Path('tail.json').write_text(json.dumps(dict(left1=x),indent=2))
