"""Two outcome-changing paired interventions. Same viewing horizon per pair."""
from movies10 import *
def paired(favorable):
    key='aware_1671' if favorable else 'resume_253'
    a=np.load(P/('trace_'+key+'.npz'))
    end=int(a['stop'].min())
    L,R=(-19,54) if favorable else (-26,75)
    h=.276*9/16*(R-L)/1.9
    f=canvas('保留新增项，后车晚一步到达' if favorable else '新增项也会阻止有效的避让')
    axes=[]
    for j,s in enumerate(['不计新增项','计入新增项']):
        top=.864-j*.377
        line(f,.026,top-.015,s,9.2,col='#abefe2',ha='left')
        u=f.add_axes([.025,top-.334,.95,.276]);axes.append(u)
        junction(u,a['q'][0,0,3,0],L,R,h)
        scale(u,(R-L)/2)
    line(f,.5,.101,'两次均检查全部车对。第一步干预不同，后车到达路口的时刻随之改变。' if favorable else '两次均检查全部车对。自车在 0.8 s 作出不同选择，横穿车恢复通行的时刻随之改变。',7.9,col='#e2f0fc')
    def draw(n):
        for j,u in enumerate(axes):
            q=a['q'][j];p=q[n]
            gap=a['g'][j,n,5]
            for o in [1,2,3,0]:
                x,y=p[o,:2]
                off=[(-14 if x>R-8 else 12,-16 if y>1.7 else 16),(-19,17),(-20,15),(23,-13 if y<0 else 11)][o]
                if o==3 and (y>h-2.4 or y< -h+2.4):off=None
                veh(u,q,n,o,off,7.3,bad=(gap<=0 and o in (2,3)))
            if abs(p[3,1])>h-2.4:
                note(u,(p[3,0]-L)/(R-L),.105 if p[3,1]<0 else .82,('C 距交会点' if p[3,1]<0 else 'C 已通过')+' %.1f m'%abs(p[3,1]),WHT,7.3,'center')
            msg='R 与 C 首次接触　%.2f s'%(n*.04) if gap<=0 else 'R 与 C 投影间隙　%.2f m'%gap
            line(f,.975,.849-.377*j,msg,8.7,'#ffac81' if gap<=0 else '#f6d890','right')
    render(f,draw,end,'gain' if favorable else 'loss')
if __name__=='__main__':
    paired(True);paired(False)

