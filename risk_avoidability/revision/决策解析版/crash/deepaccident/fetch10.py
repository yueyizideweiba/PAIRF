from pathlib import Path
import json,fetch
root=Path('external')
fetch.IDS[9]='1hLgDv3bM_LP7eITmEZKQYZ2KNxVrkNZ4'
fetch.hashes=json.loads((root/'hash9.json').read_text())
fetch.get(root,9)
