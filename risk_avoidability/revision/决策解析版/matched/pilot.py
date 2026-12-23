from analyze import *
folders=['complete','joint','arrival','clearance','independent']
d=pd.concat([pd.read_csv(n+'.csv') for n in folders],ignore_index=True)
def create(d):
 x=d.copy()
 x['te']=x.de/x.v;x['tc']=x.dc/x.c;x['tr']=x.dr/x.r;x['trc']=x.tr-x.tc;x['tre']=x.tr-x.te;x['tce']=x.tc-x.te
 x['rear']=x.dr-x.de-4.6;x['dv']=x.v-x.r
 x['gap']=x.rear+(x.v*x.v-x.r*x.r)/9.-x.r
 x['cvar']=x.c1-x.c5;x['remaining']=x.dc-x.c**2/(-2*x.c5.clip(upper=-.01))
 x['cvel']=x.dc/(x.c-1.6*x.c20);x['shift']=x.tr-x.cvel
 x['h']=x.h.abs()
 return x
d=create(d)
features='h b de dc dr v c r lag r1 r5 c1 c5 c20 cvar te tc tr trc tre tce rear dv gap remaining cvel shift'.split()
d['bad']=d.yother&~d.xother;d['good']=d.xother&~d.yother;d['saved']=d.xego&~d.yego
if __name__=='__main__':
 print(d.assign(typ=np.select([d.saved&d.bad,d.saved,d.good,d.bad],['swap','saved','good','bad'],default='same')).groupby(['typ'])[features].median().T.round(2))
 print(d.assign(typ=np.select([d.saved&d.bad,d.saved,d.good,d.bad],['swap','saved','good','bad'],default='same')).groupby(['typ'])[features].quantile([.1,.9]).T.round(2))
 print(d.groupby(['xmask','ymask']).size())
 print(d.groupby([d.suite%4<2,d.cvar.abs()>.12,d.trc>0,d['shift']>0])['good bad saved yother xother'.split()].sum())
