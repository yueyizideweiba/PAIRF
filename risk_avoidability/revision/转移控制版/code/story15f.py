from roads10 import *
from framework15 import savefig
from pathlib import Path
D15=Path(__file__).parent/'study/x15'
def render(short=False):
    H=3.03 if short else 4.52
    f,ax=layout(2 if short else 3,1,H,.265,.018,space=.069)
    t=112
    panels=['（a）保持速度与方向','（b）去除 P　先向上方偏转','（c）计入 P　延后向下方偏转']
    for j,(u,name) in enumerate(zip(ax[:,0],['hold','off','full'][int(short):]),int(short)):
        data=np.load(D15/f'real_229_{name}.npz')
        q=data['xy'];g=data['g']
        assert (g[:t]>0).all() and (g[t,5]<=0)==(j==1)
        hx=28.
        h=hx*u.get_position().height*H/(u.get_position().width*width)
        junction(u,q[0,3,0],-2.,54.,h,-1.3)
        for o,off in [(0,(16,17) if j!=1 else (29,16)),(2,(-26,21)),(3,(34,6))]:
            veh(u,q,t,o,off,8.6,bad=j==1 and o>1)
        u.text(.011,.894,('（'+('abc'[j-int(short)])+panels[j][2:]),transform=u.transAxes,va='center',fontsize=9.25,color='white',path_effects=[pe.withStroke(linewidth=2,foreground=ink)])
        label(u,.99,.085,'R 与 C 首次接触' if j==1 else 'R 与 C 分离','right',8.8)
        u.plot([3,8],[-h+.02]*2,lw=1.05,c=ink);u.text(9,-h+.02,'5 m',va='center',fontsize=8.1)
    keylines(f,[(NAME[i],COL[i],LINK[i]) for i in [0,2,3]],y=.125,sz=8.8)
    savefig(f,'story15s' if short else 'story15f')
if __name__=='__main__':render();render(True)

