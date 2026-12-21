import conditional as c
from loop import run
if __name__=='__main__':
    for seed in (90451,90217):
        run(seed,512,18,['hold','idm','cv','basic','map','pair'])
    c.activate()
    for seed in (90451,90217):
        run(seed,512,18,['pair','nopair','brake','legacy','hard'])
