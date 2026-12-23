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
 auto solve=[&](const vector<int>&candidates,bool shortOnly){
   bool active[8][3]={};bool any=false;
   for(int i:candidates) for(int m=0;m<8;m++)for(int p=0;p<3;p++)if(abs(pred[i].bg[m][p]-pred[r].bg[m][p])>eps){
     active[m][p]=true;any=true;
   }
   if(!any)return;
   if(!shortOnly)d.free=1;
   for(int i:candidates){
     Estimate &a=pred[i];
     a.full=a.common=a.pos=a.peakD=a.peakN=a.peakP=a.rise=0;
     double rise[8]={};
     for(int m=0;m<8;m++){
       double f=0,c=0;
       for(int p=0;p<3;p++)if(active[m][p]){
         double u=a.bg[m][p],v=ref.bg[m][p];
         f=max(f,u);c=max(c,min(u,v));rise[m]=max(rise[m],u-v);
         for(int t=0;t<min(steps-j,50);t++){
           double y=a.pk[m][p][t],z=ref.pk[m][p][t];
           a.peakN=max(a.peakN,min(y,z));a.peakP=max(a.peakP,y-z);
         }
       }
       a.peakD=max(a.peakD,f);a.rise=max(a.rise,rise[m]);
       a.s[m]=f;a.full+=b.m[m].prob*f;a.common+=b.m[m].prob*c;
     }
     a.pos=cvar(rise,b);a.tail=cvar(a.s,b);
     if(!shortOnly){
       double excess=a.peakN+a.peakP-a.peakD;
       if(excess>1.e-8)d.flagged=1;
       for(int m=0;m<8;m++)if(a.branchOrder[m]*ref.branchOrder[m]==2)d.order=1;
       d.rev=max(d.rev,excess);
       if(excess< -1e-8||excess>min(a.peakN,a.peakP)+1e-8)throw runtime_error("peak identity");
     }
   }
   auto scoreAt=[&](int m,int i){
     auto &a=pred[i];
     if(m==2)return a.common;
     if(m==4)return a.tail;
     if((m==5||m==9)&&a.rise>eps)return 1e6;
     if(m==6)return a.peakN+a.peakP;
     if(m==7&&a.peakD>eps&&i!=r)return 1e6;
     if(m==14&&a.peakD>ref.peakD+eps&&i!=r)return 1e6;
     if((m==12||m==13)&&i!=r){
       if(a.peakD>.10+eps)return 1e6;
       if(m==13&&a.rise>eps)return 1e6;
     }
     if(m==8)return a.common+a.pos;
     if(m==11)return a.peakD;
     return a.full;
   };
   for(int m=2;m<15;m++)if((m==9)==shortOnly&&m!=10){
    int pick=r;
    for(int i:candidates)if(cost(i)+scoreAt(m,i)<cost(pick)+scoreAt(m,pick)-eps)pick=i;
    if(scoreAt(m,pick)>=scoreAt(m,r)-eps)pick=r;
    d.id[m]=pick;
   }
   if(!shortOnly){d.change=d.id[6]!=d.id[11];d.affected=d.id[8]!=d.id[3];}
 };
 fill(d.id,d.id+modes,r);d.id[10]=rr;d.possible=ok.size()>1;
 solve(ok,false);solve(near,true);
 int coast=-1;
 for(int i=0;i<n;i++)if(o[i].id==18)coast=i;

 const Cars &s=obs.back();
 const Vehicle &e=s[E],&c=s[C],&rear=s[R];
 double de=g.line-e.x, dc=-axial(c,g),v=e.v;
 double ac=(c.v-obs[obs.size()-6][C].v)/.4;
 double te=eta(de,v),tc=eta(dc,c.v);
 double dr=g.line-rear.x,tr=eta(dr,rear.v);

 // Treating a possible crossing as a finite braking horizon.
 auto stoprule=[&](int h,double rearLag,double bound){
   if(de<=3.6||v<1.||dc< -4.||tc>te||dc-te*c.v< -bound)return r;
   if(dc<3.6&&tc<te-1.4)return r;
   Plan q=x; Cars z=s; double minR=100;
   for(int l=0;l<min(65,MAXT-j);l++){
     if(l>=x.d)q.b[j+l]=6.;
     q.apply(z,j+l);
     z[R].step(l*dt<rearLag+x.d*dt?0.:-4.5,0);
     minR=min(minR,gap(z[E],z[R]));
     if(z[E].v<.01&&z[R].v<.01)break;
   }
   if(minR<.3||z[E].x>g.line-3.7)return r;
   // Select weakest current request that retains a feasible stop at next update.
   for(int i=0;i<n;i++)if(o[i].id>=18&&o[i].id<=21){
     Cars y=s;Plan p=o[i].q;
     for(int l=0;l<min(65,MAXT-j);l++){
       if(l>=x.d+5)p.b[j+l]=h;
       p.apply(y,j+l);
       if(y[E].v<.01)break;
     }
     if(y[E].x<g.line-4.1||o[i].id==21){
       if(o[i].id==18||pred[i].shortgap<.3)return r;
       return i;
     }
   }
   return r;
 };

 int base=stoprule(4,1.,8.5);
 for(int m=15;m<modes;m++)d.id[m]=base;
 d.id[21]=r;
 double front=100;
 if(coast>=0){
   Cars w=s;Plan q=o[coast].q;
   double af=clamp((s[F].v-obs[obs.size()-6][F].v)/.4,-5.,0.);
   for(int l=0;l<min(steps-j,65);l++){
     q.apply(w,j+l);w[F].step(l<20?af:0.,0.);
     front=min(front,gap(w[E],w[F]));
   }
 }
 double zone=2.3+(.925+.925*abs(cos(g.theta)))/sin(g.theta);
 auto permit=[&](double cap){
    double exit=max(0.,(de+zone)/max(.4,e.v));
    double t=min(exit,max(0.,(cap-c.v)/2.5));
    double left=dc-c.v*t-1.25*t*t-cap*(exit-t);
    return left>zone+.30;
 };
 bool pass=(coast>=0&&front>1.5&&de> -zone&&pred[coast].shortgap>=.30);
 bool enter[22]={};
 auto pairArrival=[&](int i,int u){
    Cars w=s;Plan q=o[i].q;
    double hl[100]={};double sum=0.;
    auto &driver=b.m[u];
    for(int l=0;l<min(75,MAXT-j);l++){
      Cars test=w;test[C].v=0;test[C].y=-500.;
      hl[l]=b.predict(test,g,driver).r;
      w[R].step(l<driver.lagr?0.:hl[l-driver.lagr],0.);
      w[F].step(0.,0.);q.apply(w,j+l);
      sum+=dt;
      if(w[R].x>=g.line)break;
    }
    return sum+max(0.,g.line-w[R].x)/max(1.,w[R].v);
 };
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

   bool untouched=e.v>=obs.front()[E].v-eps&&fabs(e.y)<eps;
   for(int l=j;l<=j+x.d;l++)untouched&=fabs(x.h[l])+fabs(x.b[l])<eps;
   bool open=untouched&&te>0&&tc>te&&tr>te&&dc>4&&front>1.5&&pred[coast].shortgap>=.30&&ac<-.1;
   // Add a counterfactual resumption after the observed slowdown. Check
   // whether a bounded-speed return would occupy the same space as E.
   Cars k=s;Plan keep=o[coast].q;double clearance=100.;
   for(int l=0;l<min(steps-j,65);l++){
     keep.apply(k,j+l);k[C].step(clamp((b.vc-k[C].v)/.6,0.,2.),g.theta);
     clearance=min(clearance,gap(k[E],k[C]));
   }
   if(open){
     // Earliest crossing if C immediately accelerates to the higher of its
     // observed peak speed and its current speed plus the speed lost so far.

     double limit=b.vc;

     for(int l=0;l<3;l++){
       double cap=limit+double(l)*.5;
       double dist=de+2.3+(.925+.925*abs(cos(g.theta)))/sin(g.theta);
       double exit=dist/e.v;
       double t=min(exit,max(0.,(cap-c.v)/2.5));
       double rem=dc-c.v*t-1.25*t*t-cap*(exit-t);
       double border=2.3+(.925+.925*abs(cos(g.theta)))/sin(g.theta);
       if(rem>border+.30){
         d.id[30+l]=coast;
         if(inc>eps)d.id[27+l]=coast;
       }
     }
     for(int h=0;h<3;h++)if(permit(b.vc+.5*h)){
        enter[h]=inc>eps;enter[h+3]=true;
     }
     double later=0.;
     for(int u:{0,4})later=max(later,pairArrival(r,u)-pairArrival(coast,u));
     bool harm=inc>eps||later>eps;
     // A larger allowance on recovered C speed when neither surrogate detects a disadvantage.
     enter[6]=permit(b.vc+(harm?0.:.5));
     enter[7]=permit(b.vc+(inc>eps?0.:.5));
     enter[8]=permit(b.vc+(absolute>eps?0.:.5));
     enter[9]=permit(b.vc+(later>eps?0.:.5));
     // Does a constant-speed R have room to come after a resuming C?
     // The directional time margin approximates whether braking E can help R.
     double Renter=(dr-zone)/max(.4,rear.v);
     double Cexit=(dc+zone)/max(.4,c.v);
     const double arrival[3]={tr-tc-zone/max(c.v,.4),Renter-Cexit,tr-tc};
     if(permit(b.vc+.5)){
         enter[19]=inc>eps;
         enter[20]=true;
         if(arrival[1]>0.){
             enter[16]=inc>eps;
             enter[17]=true;
             enter[18]=enter[21]=absolute>eps;
         }
     }
     for(int ix=0;ix<3;ix++){
       if(permit(b.vc+.5) && arrival[ix]>.0){
        enter[10+ix*2]=inc>eps;enter[11+ix*2]=true;
       }
     }
     if(clearance>.30){
       if(inc>eps)d.id[24]=coast;
       d.id[25]=coast;
       if(absolute>eps)d.id[26]=coast;
     }
     if(inc>eps)d.id[16]=d.id[21]=coast;
     if(absolute>eps)d.id[17]=coast;
     d.id[18]=coast;
     if(inc>.5)d.id[19]=coast;
     if(inc>eps&&tr-tc<1.5)d.id[20]=coast;
     if(inc>eps&&pred[coast].e<=ref.e+eps)d.id[22]=coast;
     if(inc>eps&&pred[coast].e<=.05)d.id[23]=coast;
   }
 }
 for(int k=0;k<modes;k++){
   if(k>=49&&k<=53)d.id[k]=r;
   bool commit=false;
   if(k>=33&&k<55){
     int h=k-33;
     if(pass&&(enter[h]||(x.commit&&permit(b.vc+(h>=10?.5:h>=6?0.:.5*(h%3)))))){
       commit=true;d.id[k]=coast;
     }
   }
   int a=d.id[k];d.backup[k]=o[a].second;d.cmd[k]=o[a].q;d.cmd[k].commit=commit;d.id[k]=o[a].id;
 }
 return d;
}
