from analysis_triad import *
def derive(d):
    outrows=[]
    for k,g in d.groupby(['ds','r','e']):
        g=g.sort_values('f')
        for j,h in g.groupby(g.f.diff().ne(2).cumsum()):
            v=h.phase.values
            for i in np.flatnonzero((v>0)&np.r_[True,v[:-1]==0]):
                safe=np.flatnonzero(v[i:]==0)
                end=i+safe[0] if len(safe) else len(v)
                h4=np.flatnonzero(v[i:end]==3)
                if not len(h4) or h4[0]==0 or i==0:continue
                stop=i+h4[0]
                val=np.diff(h.we.iloc[i:stop+1].values)/.08
                outrows.append([*k,h.f.iloc[i],h.f.iloc[stop-1],h.f.iloc[stop],len(val)*.08/.7,val.max(),h.f.iloc[i+1+val.argmax()]])
    return pd.DataFrame(outrows,columns=['ds','r','e','warning','last','lost','tai','wcs','worst'])
if __name__=='__main__':
    v=pd.read_csv(out/'decisions.csv.gz').query("not site and policy=='full'")
    for mode in ['free','road']:
        t=derive(v[v.domain==mode])
        print(mode,len(t),t.tai.median(),(t.tai<1).sum())
        print(t.sort_values('tai',ascending=False).head(4).to_string(index=False))
        t.to_csv(out/f'time_{mode}.csv',index=False)
    d=v.query('domain=="road"')
    for name,s in [('combo_saved',d.combo&d.saved),('turn_saved',d.steer&~d.combo&d.saved),('new',d.selected_new)]:
        print(name,d[s].groupby(['ds','r','e']).f.agg(['min','max','size']).nlargest(4,'size'))
