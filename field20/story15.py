from roads10 import *
from framework15 import savefig
from pathlib import Path
D15=Path(__file__).parent/'study/x15'
def render():
    H=3.85
    f,ax=layout(3,1,H,.265,.018,space=.069)
    t=114
    panels=['（a）保持速度与方向','（b）去除 P　先转向后制动','（c）完整决策　直线制动']
    for j,(u,name) in enumerate(zip(ax[:,0],['hold','off','full'])):
        data=np.load(D15/f'trace_1_{name}.npz')
        q=data['xy'];g=data['g']
        assert (g[:t]>0).all() and (g[t,5]<=0)==(j==1)
        hx=35.
        h=hx*u.get_position().height*H/(u.get_position().width*width)
        junction(u,q[0,3,0],1.,71.,h)
        for o,off in [(0,(-12,21) if j!=1 else (28,15)),(2,(16,24) if j==2 else (-26,22)),(3,(34,2))]:
            veh(u,q,t,o,off,8.6,bad=j==1 and o>1)
        label(u,.009,.915,panels[j],size=9.15)
        label(u,.99,.085,'R 与 C 首次接触' if j==1 else 'R 与 C 分离','right',8.8)
        u.plot([3,8],[-h+1.15]*2,lw=1.05,c=ink);u.text(9,-h+1.15,'5 m',va='center',fontsize=8.1)
    keylines(f,[(NAME[i],COL[i],LINK[i]) for i in [0,2,3]],y=.125,sz=8.8)
    savefig(f,'story15')
if __name__=='__main__':render()

