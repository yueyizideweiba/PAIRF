// Matched actions. Observer estimates the same latent driver from the factual prefix only.
// No source frame beyond the query, event tag, or ground-truth parameter enters the rollout.
#include <cmath>
#include <algorithm>
using namespace std;
struct Car {double x,y,v,w,c,s;};
inline double gap(Car a,Car b){
 double x=b.x-a.x,y=b.y-a.y,c=fabs(a.c*b.c+a.s*b.s),s=fabs(a.s*b.c-b.s*a.c);
 double l=2.3*(1+c)+.925*s,w=.925*(1+c)+2.3*s;
 return max(max(fabs(x*a.c+y*a.s)-l,fabs(x*a.s-y*a.c)-w),max(fabs(x*b.c+y*b.s)-l,fabs(x*b.s-y*b.c)-w));
}
inline void advance_car(double& x,double& v,double a){double u=max(0.,v+.08*a);x+=.04*(u+v);v=u;}
struct World{
 Car e,f,r,c;
 double qa[92],qb[92];
 bool release=false;
 int law=0;
 double follow(const Car &l,double rv)const {
   double gap=max(.1,l.x-r.x-4.6),v=r.v;
   if(law==1){
      double tau=1.1,b=4.5;
      double vmax=sqrt(pow(b*tau,2)+l.v*l.v+2*b*max(0.,gap-2.))-b*tau;
      return clamp((min(rv,vmax)-v)/.8,-5.,2.);
   }
   return clamp(.5*(l.v-v)+.3*(gap-2-1.2*v),-5.,min(2.,max(0.,1.5*(rv-v))));
 }
 void react(int j,int b,int lag,int rear_lag,double rv,double cv,double ev,bool aware) {
   const Car& lead=e.x>r.x&&fabs(e.y)<1.85?e:f;
   double h=10+1.5*r.v+r.v*(r.v-lead.v)/sqrt(60.),u=r.v/max(1.,rv),g=h/max(1.,lead.x-r.x);
   qa[j+20]=clamp(3.*(1-u*u*u*u-g*g),-6.,3.);
   if(law){
     double mix=law==1?double(fabs(e.y)<1.85):clamp((2.75-fabs(e.y))/1.8,0.,1.);
     qa[j+20]=mix*follow(e,rv)+(1-mix)*follow(f,rv);
   }
   double dx=c.x-e.x,dy=-c.y,dr=c.x-r.x;
   double tr=dr/max(.5,r.v),te=dx/max(.5,e.v),tc=dy/max(.5,c.w);
   double stop=-min(5.,c.w*c.w/max(.5,2*(dy-3.4))),go=clamp((cv-c.w)/.6,0.,2.4);
   if(aware&&dr>0&&tr<2.5&&c.y<3.2&&c.w>.4&&fabs(tr+c.y/c.w)<1)
     qa[j+20]=min(qa[j+20],-min(5.,r.v*r.v/max(1.,2*(dr-4))));
   if(b==0)qb[j]=0;
   if(b==1)qb[j]=dx>-4&&dy>3.4&&te<tc+.3?stop:go;
   if(b==2){if(j>=10&&e.v<ev-.95)release=true;
     qb[j]=!release&&dx>-4&&dy>3.4&&te<tc+.3?stop:go;}
   if(b>=3){
    double margin=b==3?.45:1.;
    if(dx< -3.5||dy<3.4||(j>=10&&(te>tc+margin||e.v<1.5)))release=true;
    bool conflict=dr>0&&tr<2.5&&tr<tc+margin; if(b==4 && law==2)conflict=dr>0&&tr<2.6;
    qb[j]=dy>3.4&&(!release||conflict)?stop:go;
   }
   advance_car(r.x,r.v,qa[j+20-rear_lag]);
   advance_car(c.y,c.w,j>=lag?qb[j-lag]:0.);
 }
};
Car read(const double *h){double a=M_PI_2-h[4];return {h[0],h[1],h[2],h[3],cos(a),sin(a)};}
extern "C" void paired(int n,int step,const double* hist,const double* poses,const double* lag_obs,const double* both,double* out){
 int t=step/2;
 for(int i=0;i<n;i++){
  const double *past=hist+i*(step+41)*20,*h=past+40*20,*obs=h+step*20,*end=poses+i*28*225;
  auto start=World{read(h),read(h+5),read(h+10),read(h+15)};
  if(fabs(start.c.s)<.707)continue;
  const int rear_lag=int(round(lag_obs[i]/2.0));
  for(int q=0;q<20;q++){
    const double *ob=past+40*q;
    const Car e=read(ob),r=read(ob+10);
    const double u=r.v/max(1.,past[12]);
    const double g=(10.+1.5*r.v+r.v*(r.v-e.v)/sqrt(60.))/max(1.,e.x-r.x);
    start.qa[q]=clamp(3.*(1-u*u*u*u-g*g),-6.,3.);
  }
  for(int z=0;z<60;z++){
   start.law=both[i]>0?0:(z<30?1:2);
   if(start.law)for(int q=0;q<20;q++){
      World w=start;w.r=read(past+40*q+10);w.e=read(past+40*q);
      start.qa[q]=w.follow(w.e,past[12]);
   }
   int b=z%5,lag=(z/5)%3==0?3:(z/5)%3==1?9:15;
   bool aware=(z%30)>=15;
   double *p=out+((i*60+z)*29)*7;
   World factual=start,ref=start;
   double err=0;
   auto tick=[&](World &w,int j){w.react(j,b,lag,rear_lag,past[12],h[18],h[2],aware);};
   for(int j=0;j<t;j++){
    auto x=h+(j+1)*40;tick(factual,j);tick(ref,j);
    factual.e=read(x);factual.f=read(x+5);ref.f=factual.f;ref.e.x+=.08*ref.e.v;
    double dr=factual.r.v-x[12],dc=factual.c.w-x[18];
    err+=min(9.,dr*dr+dc*dc);
   }
   double prior=(aware?.3:.7)/15.;
   double w=prior*exp(-min(16.,err/max(1,t)*2.));
   factual.r=read(obs+10);factual.c=read(obs+15);
   double af=step?clamp((obs[7]-obs[7-100])*5.,-5.,2.):0.;
   for(int a=0;a<=28;a++){
    World cur=a==28?ref:factual;double *s=p+7*a;
    s[0]=w;
    auto ep=end+(a%28)*225;
    for(int j=0;j<62-t;j++){
     tick(cur,t+j);advance_car(cur.f.x,cur.f.v,j<15?af:0.);
     if(a==28)cur.e.x+=.08*cur.e.v;
     else if(j<37){
      double x=obs[0]+ep[j*2+1],y=obs[1]+ep[75+j*2+1],aa=ep[150+j*2+1];
      cur.e={x,y,(x-cur.e.x)/.08,(y-cur.e.y)/.08,cos(aa),sin(aa)};
     }else cur.e.x+=.08*cur.e.v;
     double d[6]={gap(cur.e,cur.f),gap(cur.e,cur.r),gap(cur.e,cur.c),gap(cur.f,cur.r),gap(cur.f,cur.c),gap(cur.r,cur.c)};
     for(int k=0;k<6;k++)s[1+k]=max(s[1+k],d[k]<=0?1.:.5*max(0.,1.-d[k]/1.5));
    }
   }
  }
 }
}
