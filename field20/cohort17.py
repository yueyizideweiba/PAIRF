from batch17 import run
import sys
plan=[('restart',7511437,3072),('resume',7511453,1536),('cross',7511467,1536),('aware',7511473,1536),('cutbrake',7511483,768),('abort',7511489,768),('merge',7511491,768)]
modes=['hold','renew17solo','renew17previous','renew17plain','renew17resplain','renew17res','renew17absres']
if __name__=='__main__':
 for k,s,n in plan[int(sys.argv[1])::int(sys.argv[2])]:run('test17',k,s,n,modes)

