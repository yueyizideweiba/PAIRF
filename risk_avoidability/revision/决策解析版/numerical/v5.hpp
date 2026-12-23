// Observation-only interface. New steering is a C1 perturbation of queued headings.
#include "dynamics.hpp"
struct Driver{int rear,cross,lagr,lagc;double prob;};
struct Belief{
 static constexpr int K=8;
 Driver m[K];double scoreR[2]={},scoreC[4]={};double vmax=0,vc=0;
 Reaction predict(const Cars&s,Road g,const Driver&u)const{
  auto &e=s[E],&r=s[R],&c=s[C],&f=s[F];
  double dc=-axial(c,g),dr=g.line-r.x,de=g.line-e.x;
  double tr=eta(dr,r.v),te=eta(de,e.v),tc=eta(dc,c.v);
  double p=clamp((2.65-fabs(e.y))/1.65,0.,1.);
  auto law=[&](Vehicle l){double d=l.x-r.x;return u.rear==0?braking(d,r.v,l.v,1.,5.5):clamp(.55*(l.v-r.v)+.36*(d-6.6-1.2*r.v),-5.5,2.);};
  double ar=min((vmax-r.v)*1.8,p*law(e)+(1-p)*law(f));
  if(dr>0&&tr<2.4&&dc>-3.5&&c.v>.5&&abs(tr-tc)<(u.rear?.92:1.42))
   ar=min(ar,stop(dr,r.v,5.5));
  double ac=clamp((vc-c.v)*1.2,0.,2.);
  double tq=(sqrt(c.v*c.v+4*max(0.,dc+3.4))-c.v)/2;
  bool yield=de>-3.4&&te<tq+.45&&te>tc-2.3;
  if(u.cross==2)yield=de>-3.4&&te<tq+.8;
  if(u.cross==3)yield=yield||(dr>-3.4&&tr<tq+.6&&tr>tc-2);
  if(u.cross&&dc>3.5&&yield)ac=stop(dc-.40-c.v*u.lagc*dt,c.v,5.5);
  return {ar,ac};
 }
 Belief(const vector<Cars>&obs,Road g){
  for(auto &s:obs){vmax=max(vmax,s[R].v);vc=max(vc,s[C].v);}
  // Fit rear and transverse accelerations separately with their own lagged observations.
  double z=0;int k=0;
  for(int r=0;r<2;r++)for(int c=0;c<4;c++){
    Driver u{r,c,0,0,0};double er=1e6,ec=1e6;
    for(int lag:{3,8,13}){
     double rr=0,cc=0;
     for(int j=max(13,(int)obs.size()-17);j+1<(int)obs.size();j++){
       Driver trial=u;trial.lagc=lag;trial.lagr=lag;Reaction a=predict(obs[j-lag],g,trial);
       rr+=min(9.,pow((obs[j+1][R].v-obs[j][R].v)/dt-a.r,2));
       cc+=min(9.,pow((obs[j+1][C].v-obs[j][C].v)/dt-a.c,2));
     }
     if(rr<er){er=rr;u.lagr=lag;}
     if(cc<ec){ec=cc;u.lagc=lag;}
    }
    u.prob=exp(-min(12.,.08*(er+ec)));z+=u.prob;m[k++]=u;
  }
  for(auto &u:m)u.prob/=z;
 }
};
struct Option{Plan q;int id,second;double cost;bool mild;};
struct Estimate{
 bool valid=true;double e=0,shortgap=100,clear=0,common=0,pos=0,full=0,peakN=0,peakP=0,peakD=0,tail=0;
 int order=0;int branchOrder[8]={};double own[8][3]={},bg[8][3]={},pk[8][3][50]={},s[8]={},rise=0;
};
constexpr double eps=1e-9;
struct Decision{int id[modes]={},backup[modes]={};int flagged=0,wrong=0,order=0,free=0,change=0,affected=0,possible=0;double rev=0;Plan cmd[modes];};
double cvar(double*v,const Belief&b){
 int idx[8]={0,1,2,3,4,5,6,7}; sort(idx,idx+8,[v](int i,int j){return v[i]>v[j];});
 double mass=.25,ans=0;for(int i:idx){double m=min(mass,b.m[i].prob);ans+=m*v[i];mass-=m;}return ans*4;
}
vector<Option> propose(const Plan&x,int j,const Vehicle&e,bool rigid){
 vector<Option> a;int t=j+x.d;
 double speed=max(4.,e.v);double sign=0;
 for(int l=t;l<t+25;l++)if(abs(x.h[l])>1e-5)sign=copysign(1.,x.h[l]);
 for(int h:{0,-1,1,-2,2,3,-3}){
  if(h&&abs(h)!=3&&(sign||fabs(e.y)>.12))continue;
  if(abs(h)==3&&(!sign||rigid))continue;
  for(int b=0;b<6;b++){
   if(rigid&&b>=4)continue;
   Plan q=x;
   for(int l=0;l<5;l++)q.b[t+l]=b==4?(l<2?5.:0.):b==5?(l<2?x.a:0.):b*2.;
   if(h){
    for(int l=0;l<25;l++){
     double w=pow(sin(M_PI*(l+1)/25.),2);
     if(abs(h)==3){
       double base=x.h[t+l];
       q.h[t+l]=base*(1+(h>0?.20:-.55)*w);
     }else q.h[t+l]=clamp(1.2*h*w/speed,-.27,.27);
    }
   }
   double cost=.008*(pow(q.b[t]/6.,2)+(abs(h)==3?.1:h*h*.25));
   bool mild=abs(h)<=1&&(b<2||b==5);
   a.push_back({q,6*(h+3)+b,0,cost,mild});
  }
 }
 return a;
}
Estimate evaluate(const Option&o,const Belief&b,const vector<Cars>&obs,Road g,int j,int next){
 int L=min(steps-j,50);
 Estimate a;Plan q=o.q;int boundary=j+q.d+5;
 // Two successive actions, then a receding backup rule from the same predicted states.
 for(auto &u:b.m){
   int m=&u-b.m;Cars s=obs.back();Plan x=q;
   double f=clamp((s[F].v-obs[obs.size()-5][F].v)/(.32),-5.,1.);
   Reaction past[70];
   for(int t=-13;t<0;t++)past[t+13]=b.predict(obs[obs.size()-1+t],g,u);
   int order=0;
   for(int l=0;l<L;l++){
     int t=j+l;
     if(l>=5&&l%5==0){
       double v=s[E].v,dg=g.line-s[E].x,dc=-axial(s[C],g);
       double brake=0;
       if(dg>-3.4&&dc>-3.4&&abs(eta(dg,v)-eta(dc,s[C].v))<1.25&&dg>.2)brake=clamp(v*v/(2*max(.4,dg-3.9)),0.,6.);
       if(s[F].x-s[E].x-4.6<1.3*v)brake=max(brake,clamp((v-s[F].v)*1.75,0.,6.));
       if(l==5)brake=next;
       for(int k=0;k<5;k++)x.b[t+x.d+k]=brake;
     }
     past[l+13]=b.predict(s,g,u);
     s[R].step(past[l+13-u.lagr].r,0);s[C].step(past[l+13-u.lagc].c,g.theta);
     s[F].step(l<15?f:0.,0);x.apply(s,t);
     if(abs(s[E].y)+2.3*abs(sin(s[E].h))+.925*abs(cos(s[E].h))>3.65)a.valid=false;
     if(!order&&(s[R].x>=g.line||axial(s[C],g)>=0))order=s[R].x>=g.line?1:2;
     Vec d=gaps(s);
     for(int p=0;p<3;p++){
      if(t<boundary)a.shortgap=min(a.shortgap,d[p]);
      a.own[m][p]=max(a.own[m][p],score(d[p]));
      a.bg[m][p]=max(a.bg[m][p],a.pk[m][p][l]=score(d[p+3]));
     }
   }
   a.order|=order;a.branchOrder[m]=order;
   a.e+=u.prob**max_element(a.own[m],a.own[m]+3);
 }
 a.clear=1-a.e;
 return a;
}
Decision plan(const vector<Cars>&obs,const Plan&x,const Road&g,int j){
 Belief b(obs,g);Decision d;auto all=propose(x,j,obs.back()[E],false);
 vector<Option> o;vector<Estimate> pred;
 for(auto &a:all){
   bool same=false;
   for(auto &v:o)if(a.q.h==v.q.h&&a.q.b==v.q.b){same=true;break;}
   if(same)continue;
   Estimate z=evaluate(a,b,obs,g,j,0);
   // Lateral envelope under full release bounds the displacement if we later reduce braking.
   Plan coast=a.q; Cars test=obs.back();
   for(int l=j;l<min(steps,j+x.d+25);l++){
     coast.apply(test,l);
     if(fabs(test[E].y)+2.3*fabs(sin(test[E].h))+.925*fabs(cos(test[E].h))>3.65)z.valid=false;
   }
   if(!z.valid)continue;
   if(z.e>eps&&j+x.d+5<steps)for(int backup:{3,6}){
     auto y=evaluate(a,b,obs,g,j,backup);
     if(y.valid&&y.e+0.008*pow(backup/6.,2)<z.e+0.008*pow(a.second/6.,2)-eps){z=y;a.second=backup;}
   }
   o.push_back(a);pred.push_back(z);
 }
 int n=o.size();if(!n)throw runtime_error("No lane-feasible continuation");
 auto tier=[&](int i){
  return pred[i].e>.05?2:(o[i].mild?0:1);
 };
 auto cost=[&](int i){return o[i].cost+pred[i].e+.008*pow(o[i].second/6.,2);};
 auto rigid=[&](int i){return o[i].id%6<4&&o[i].id/6!=0&&o[i].id/6!=6;};
 int r=0,rr=0;
 auto better=[&](int i,int r){return tier(i)<tier(r)||(tier(i)==tier(r)&&cost(i)<cost(r)-eps);};
 for(int i=0;i<n;i++){
   if(better(i,r))r=i;
   if(rigid(i)&&better(i,rr))rr=i;
 }
 auto &ref=pred[r];vector<int> ok,near;
 for(int i=0;i<n;i++){
   if(pred[i].shortgap+eps<min(.30,ref.shortgap))continue;
   near.push_back(i);
   bool viable=tier(i)<=tier(r)&&ref.e<=.05&&pred[i].e<=ref.e+eps;
   for(int m=0;m<8;m++)for(int p=0;p<3;p++)
     viable&=pred[i].own[m][p]<=max(.4,ref.own[m][p])+eps;
   if(viable)ok.push_back(i);
 }

 fill(d.id,d.id+modes,r); d.possible=ok.size()>1;
 int coast=-1;
 for(int i=0;i<n;i++)if(o[i].id==18)coast=i;

 const Cars &s=obs.back();
 const Vehicle &e=s[E],&c=s[C],&rear=s[R];
 double de=g.line-e.x, dc=-axial(c,g),v=e.v;
 double ac=(c.v-obs[obs.size()-6][C].v)/.4;
 double te=eta(de,v),tc=eta(dc,c.v);
 double dr=g.line-rear.x,tr=eta(dr,rear.v);
 int limited=-1;
 // Protect the option of stopping before entering the junction if cross traffic arrives first.
 Plan p=x;Cars z=s;
 for(int l=j;l<j+x.d;l++)p.apply(z,l);
 double dstop=g.line-z[E].x-4.2;
 for(int i=0;i<n;i++)if(o[i].id>=18&&o[i].id<=21){
   Plan q=o[i].q;Cars w=z;q.a=p.a;
   for(int l=j+x.d;l<j+x.d+5;l++)q.apply(w,l);
   double free=g.line-w[E].x-4.2;
   if(free>w[E].v*w[E].v/10.+.08*w[E].v||o[i].id==21){limited=i;break;}
 }
 double offset=dc-te*c.v;
 int alt=r;
 if(limited>=0&&de>3.6&&dc>0.&&tc<te&&offset>-8.5&&s[C].v>1.0&&
    dstop>0.&&o[limited].id>18&&o[limited].id>18+o[r].id%6&&
    pred[limited].shortgap>=.3&&rear.v<e.v+3.5&&dr-de>12.){
     alt=limited;
 }

 d.id[2]=alt;
 // Test emergency stopping in a straight line under the actual delay and slew limits.
 double frontR=100;double minrear=100;double left=100;double tClose=100;
 bool close=false;
 if(de>3.5&&dc>0&&tc<te&&offset>-9.&&v>2.&&dstop>0){
   Cars w=z;Plan q=x;q.a=p.a;Cars proj=s;
   double est=(rear.v-obs[obs.size()-6][R].v)/.4;
   for(int l=0;l<min(65,MAXT-j);l++){
     if(l>=x.d){q.b[j+l]=6.;q.apply(w,j+l);}
     proj[R].step(l<x.d+12?min(0.,est):-4.,0);
     if(l>=x.d)minrear=min(minrear,gap(w[E],proj[R]));
     if(w[E].v<.01)break;
   }
   left=g.line-w[E].x-3.6;
   Cars y=s;Plan c0=x;
   for(int l=0;l<min(steps-j,50);l++){
     c0.apply(y,j+l);y[C].step(0.,g.theta);
     tClose=min(tClose,gap(y[E],y[C]));
   }
   close=true;
 }
 for(int m=3;m<modes;m++){
   double safe=(m%3==0?.3:m%3==1?1.5:3.);
   if(close&&left>.4&&minrear>safe&&tClose<(m<6?.5:m<9?1.5:3.)&&limited>=0&&o[limited].id>18&&o[limited].id>18+o[r].id%6&&pred[limited].shortgap>=.3)
     d.id[m]=limited;
 }
 if(coast>=0&&coast!=r){
   // Estimate extra stopping distance the follower must absorb with this ego command.
   auto loss=[&](int i,double tau){
      Cars w=s;Plan q=o[i].q;
      double out=0.;
      for(int l=0;l<x.d+5+int(tau/dt);l++){
       q.apply(w,j+l); w[R].step(0.,0.);
       double margin=w[E].x-w[R].x-4.6+(w[E].v*w[E].v-w[R].v*w[R].v)/9.-tau*w[R].v;
       out=max(out,max(0.,2.0-margin));
      }
      return out;
   };
   double inc=0,absolute=0;
   for(double tau:{.8,1.2,1.6}){
     double a=loss(r,tau),z=loss(coast,tau);
     inc=max(inc,a-z);absolute=max(absolute,a);
   }
   // Test coasting against a bounded set of nonaccelerating cross approaches.
   double margin=100,front=100;
   for(double t:{0.,.8,1.6}){
     Cars w=s;Plan q=o[coast].q;
     double af=clamp((s[F].v-obs[obs.size()-6][F].v)/.4,-5.,0.);
     for(int l=0;l<min(steps-j,65);l++){
       q.apply(w,j+l);w[C].step(l*dt<t?min(0.,ac):0.,g.theta);
       w[F].step(l<20?af:0.,0.);
       if(t==0.)front=min(front,gap(w[E],w[F]));
       if(t==0.&&ac<-.6)continue;
       margin=min(margin,gap(w[E],w[C]));
     }
   }

   // Avoid reversing an ongoing braking or lane-change maneuver on a weak signal.
   bool uncommitted=e.v>=obs.front()[E].v-eps&&fabs(e.y)<eps;
   for(int l=j;l<=j+x.d;l++)uncommitted&=fabs(x.h[l])+fabs(x.b[l])<eps;

   bool open=uncommitted&&te>0&&tc>te&&tr>te&&dc>4&&front>1.5&&pred[coast].shortgap>=.30;
   d.free=open;d.flagged=inc>eps;

   if(open&&ac<-.1&&inc>eps)for(int m=3;m<modes;m++)d.id[m]=coast;
 }
 for(int k=0;k<modes;k++){
   int a=d.id[k];d.backup[k]=o[a].second;d.cmd[k]=o[a].q;d.id[k]=o[a].id;
 }
 return d;
}
