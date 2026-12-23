"""Keep the nominal projection/response treatment identical. Restrict only the objective's set of neighbours."""
from pathlib import Path
import shutil
d=Path('same');s=Path('closed')
if not d.exists():shutil.copytree(s,d)
x=(s/'compact.py').read_text()
old="if self.mode=='only_primary': objective=ref"
assert x.count(old)==1
x=x.replace(old,"if self.mode=='only_primary': objective=(peak[:,:,self.primary].mean(0) if self.primary is not None else ref)")
(d/'compact.py').write_text(x)
