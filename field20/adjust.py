import os,sys
from pathlib import Path
from compose import *
from write import write
for name in sys.argv[1:]:
    write(name)
    s=(dst/(name+'.src')).read_text()
    finish(name,fill(s))
