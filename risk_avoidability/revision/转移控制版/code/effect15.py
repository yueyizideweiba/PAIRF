from framework15 import *
import pandas as pd
def figure():
 d=pd.read_csv(V/'study/x15/contrasts.csv').query("group=='test' and ref=='off'").set_index('metric')
 f=plt.figure(figsize=(width,1.96));a=f.add_axes([0,0,1,1],xlim=(0,100),ylim=(0,7.1));a.axis('off')
 def lab(x,y,name,co=ink,ha='center',s=9):a.text(x,y,str(name),ha=ha,va='center',fontsize=s,color=co)
 def pos(x):return 63+22*x
 a.axhspan(6,7.06,color='#e0ebf1',lw=0)
 for x,n in zip([1,22,31,40,60,88],['场景事件','样本量','去除 P','计入 P','发生率差 / 百分点','差值及 95% 区间']):lab(x,6.53,n,ha='left' if x==1 else 'center')
 for i in [1,3]:a.axhspan(5-i,6-i,color='#f3f6f7',lw=0)
 for v in [-.6,-.3,0,.3]:
    a.plot([pos(v)]*2,[1,6],lw=.8 if v==0 else .4,color='#768a9a' if v==0 else '#c8d2db')
    lab(pos(v),.48,'%g'%v,s=8.4)
 for i,(k,name) in enumerate(zip(['hit','induced','ego','bg','success'],['全场接触','新增邻车接触','自车接触','邻车接触','无接触通行'])):
    row=d.loc[k];y=5.5-i
    c='#085984' if i<2 else '#526474'
    lab(1,y,name,c,'left');lab(22,y,int(row.n));lab(31,y,int(row.before));lab(40,y,int(row.after),c)
    a.plot([pos(row.low),pos(row.high)],[y,y],lw=1.35,c=c,marker='|',ms=4)
    a.scatter([pos(row.pp)],[y],marker='D' if i<2 else 'o',s=22,c=c,zorder=4)
    lab(99.5,y,'%+.2f  [% .2f, % .2f]'%(row.pp,row.low,row.high),c,'right',8.95)
 for h in (1,6):a.axhline(h,color='#899ba4',lw=.5)
 savefig(f,'effect15')
if __name__=='__main__':figure()
