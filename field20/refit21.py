import action21 as base
from action21 import *
from rank21 import rank
def select(F,e,h,w,valid,pol):
    return rank(F,e,h,w,valid,cost,mild,idx,pol.removeprefix('renew17'))
base.select=select
if __name__=='__main__':
    for j,k in enumerate(['restart','resume','aware','cross','occluded']):
        if j%int(sys.argv[2])==int(sys.argv[1]):run('repilot',k,1931119+j*6,1152,sys.argv[3:])
