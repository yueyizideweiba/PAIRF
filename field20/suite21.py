from pulse21 import *
from cohort17 import plan
main=[('main',k,s,n) for k,s,n in plan]
extra=[('extra',k,s,1536) for k,s in [('restart',4027151),('resume',4027169),('aware',4027177),('occluded',4027193),('cross',4027199)]]
standard='hold solo origsolo buffer bufferplain bufferraw buffermean bufferkeep exact exactplain origbuffer'.split()
if __name__=='__main__':
 for name,k,s,n in (main+extra)[int(sys.argv[1])::int(sys.argv[2])]:
    run(name,k,s,n,standard)
