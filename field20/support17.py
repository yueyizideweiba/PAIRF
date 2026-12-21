"""Secondary independent replication after observing response-specific regressions.
Compressing predicted gaps can create a spurious tail. Test the main risk with
a feasibility filter on the probability of any contact, and compare to an
event-only variant that removes positive gaps from the incremental term.
"""
import inspect,sys
import guard17
from batch17 import run
src=inspect.getsource(guard17.rank)
assert src.count('inc=d.max(-1)')==1
src=src.replace('inc=d.max(-1)',"""if 'exact' in mode:
        d=((e>=1.)&(h<1.)).astype(float)
    inc=d.max(-1)""")
exec(src,vars(guard17))
groups=[('restart',915009),('resume',915017),('aware',915023)]
modes=['hold','renew17solo','renew17plain','renew17resplain','renew17res','renew17rescover','renew17resexactcover']
if __name__=='__main__':
 for k,s in groups[int(sys.argv[1])::int(sys.argv[2])]:
    run('check17',k,s,1536,modes)
