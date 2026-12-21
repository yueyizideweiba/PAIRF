"""Second sample for frozen queue26, identical settings in all 18 groups."""
import runpy,sys
from pathlib import Path
s=runpy.run_path(str(Path(__file__).with_name("queue26.py")))["s"]
if __name__=='__main__':
    tag,part,parts=sys.argv[1:4]
    for j,k in enumerate(s.BASE+s.SHIFT+s.NEW):
        if j%int(parts)==int(part):
            s.run(tag,k,23241787+991*j,768,True,'hold ref adapt queue drop direct worst'.split())
