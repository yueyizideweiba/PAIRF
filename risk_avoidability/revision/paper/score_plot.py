"""Matched risk ranking and replay outcomes, with identical scales per endpoint."""
from art import *
from comparison_stats import labels,study
from sklearn.metrics import precision_recall_curve
from matplotlib.ticker import FormatStrFormatter

palette={'ru':gold,'conditional':blue,'path':teal,'centers':violet,'peak':grey,'guard':red}
styles={'ru':(0,(4,1.5)),'conditional':(0,(2,1.5)),'path':'-'}
order=['ru','conditional','centers','peak','path']


def plot():
    d=pd.read_csv(study/'benchmark.csv.gz',float_precision='round_trip')
    s=pd.read_csv(study/'compared.csv').set_index(['method','metric'])
    a=pd.read_csv(study/'matched.csv.gz').groupby('method')[['either','new_actor']].sum()
    f=plt.figure(figsize=(width,4.45))
    pr=f.add_axes([.092,.60,.355,.315])
    pr.set(xlim=(0,1),ylim=(0,1.02),xlabel='召回率',ylabel='精确率')
    pr.grid(True)
    tail={}
    for m in styles:
        p,r,_=precision_recall_curve(d.label,d[m+'0'])
        pr.step(r,p,where='post',lw=1.12,color=palette[m],ls=styles[m],label=labels[m])
        tail[m]=s.loc[(m,'ap'),'value']
    pr.legend(loc='lower left',borderaxespad=.18,labelspacing=.18,handlelength=1.7)
    pr.set_title('(a)  原位接触的精确率与召回率',fontsize=8.8,pad=6)
    grid=f.add_axes([.603,.60,.353,.315])
    grid.set_title('(b)  空间平均精度及 95% 区间',fontsize=8.8,pad=6)
    grid.grid(True,axis='x')
    grid.set(xlim=(.73,1.055),ylim=(4.6,-.55),yticks=range(5),yticklabels=[labels[m] for m in order],
             xticks=[.75,.8,.85,.9,.95,1.],xlabel='空间平均精度')
    grid.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    for i,m in enumerate(order):
        r=s.loc[(m,'grid_ap')]
        grid.errorbar(r.value,i,xerr=[[r.value-r.lo],[r.hi-r.value]],fmt='o',capsize=2.25,
                      ms=4.2,color=palette[m],mec='white',mew=.55,elinewidth=1.25)
        grid.text(1.01,i,f'{r.value:.3f}',va='center',fontsize=7.7)
    bottom=order+['guard']
    for j,(k,name) in enumerate([('either','(c)  等配额制动后的接触时刻'),('new_actor','(d)  出现新增接触对象的时刻')]):
        x=f.add_axes([.123+j*.475,.085,.345,.315])
        x.set_title(name,fontsize=8.8,pad=5)
        x.grid(True,axis='x')
        x.set(yticks=range(6),yticklabels=[labels[m] for m in bottom],ylim=(5.65,-.6),xlim=(0,500 if not j else 22),
              xticks=np.arange(0,501,100) if not j else np.arange(0,21,5))
        x.axhline(4.5,ls=(0,(3,2)),color=grey,lw=.65)
        for i,m in enumerate(bottom):
            count=a.loc[m,k]
            x.barh(i,count,height=.53,color=palette[m],alpha=.92)
            x.annotate(str(count),(count,i),xytext=(3,0),textcoords='offset points',va='center',fontsize=7.8)
    save(f,'legacy_S8_metrics')

if __name__=='__main__':
    from validation_scenes import errors
    errors()
