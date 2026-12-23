#include <iostream>
#include <fstream>
#include <stdexcept>
#include <random>
#include <map>
#include <iomanip>
#include "planner.hpp"
#include "policy.hpp"
struct Truth{
 int world,lr,lc;double brake,on,dur,rv,cv,b,time,sight,buffer;
 Reaction traffic(const Cars&s,Road g)const{
   auto &e=s[E],&r=s[R],&c=s[C],&f=s[F];
   double dr=g.line-r.x,de=g.line-e.x,dc=-axial(c,g);
   double tr=eta(dr,r.v),te=eta(de,e.v),tc=eta(dc,c.v);
   auto law=[&](Vehicle l){
     double vl=l.v,v=r.v,h=l.x-r.x-4.6;
     if(world<=76) return world%2 ? clamp(.54*(vl-v)+.29*(h-2.-time*v)+.045*(vl-v)*abs(vl-v),-b,2.) :clamp(.56*(vl-v)+.37*(min(rv,max(0.,(h-2)/time))-v),-b,2.);
     if(world<=80) return world%2 ? clamp(.55*(vl-v)+1.7*tanh((h-1.8-time*v)/5.3),-b,2.) :clamp(.53*(vl-v)+.30*(h-1.85-time*v)+.04*(vl*vl-v*v)/max(3.,h),-b,1.8);
     if(world%2) return clamp((min(rv,sqrt(pow(time*b,2)+vl*vl+2*b*max(0.,h-2.0))-time*b)-v)/.89,-b,2.);
     return clamp(.52*(vl-v)+.36*(h-1.75-time*v)+.045*(vl-v)*abs(vl-v),-b,1.9);
   };
   double p=clamp((2.55-abs(e.y))/1.55,0.,1.);
   double ar=min((rv-r.v)*1.8,p*law(e)+(1-p)*law(f));
   bool hazard=dr>0&&tr<sight&&dc>-3.45&&c.v>.25&&abs(tr-tc)<buffer+2.8/max(3.,c.v);
   if(hazard)ar=min(ar,-min(b,r.v*r.v/max(.3,2*(dr-4.5-r.v*dt*lr))));
   if(dc<3.8&&dc>-3.8&&dr>0&&tr<sight)ar=min(ar,-min(b,r.v*r.v/max(.3,2*(dr-4.5-r.v*dt*lr))));
   double ready=(sqrt(c.v*c.v+4.6*max(0.,dc+3.6))-c.v)/2.3;
   bool conflict=de>-3.7&&te<ready+buffer*.65;
   bool again=dr>-3.7&&tr<ready+buffer*.65&&tr<sight+.7;
   if(world%2==0)again=dr>-3.4&&tr<ready+buffer&&tr<sight+.2;
   // Stop before the projected footprint of a horizontal car. Once inside,
   // clear the junction. The controller anticipates its own delayed response.
   double border=2.3+(.925+.925*fabs(cos(g.theta)))/sin(g.theta);
   double rem=dc-border-1.2-c.v*dt*lc;
   bool occupied=(de>-border&&de<border)||(dr>-border&&dr<border);
   bool yield=dc>border+.10&&(conflict||again||occupied);
   // Two profiles: after a waiting phase C can commit once entry is open.
   if(dc>border+.1&&dc<border+2.&&c.v>1.2&&!occupied&&te>ready+.8&&tr>ready+.8)yield=false;
   double ac=yield?-min(b,c.v*c.v/max(.10,2*rem)):clamp((cv-c.v)/.45,0.,2.3);
   if(yield&&rem<=.10)ac=-b;
   // An independent cross driver either brakes and yields as before, or
   // coasts toward the junction after an initial approach speed reduction.
   if((world-1)%4>=2){
     double target=dc>cv*3.3?.86*cv:cv;
     ac=clamp((target-c.v)/.7,-2.5,1.4);
     double edge=dc-border-.5-c.v*dt*lc;
     // Late emergency response to an occupied crossing or a vehicle immediately approaching it.
     if(dc>border&&((de>-border&&te<.85)||(dr>-border&&tr<.85)))
       ac=-min(b,c.v*c.v/max(.1,2*edge));
   }
   return {ar,ac};
 }
};
struct Run{
 vector<Cars> obs;vector<Reaction> q;Plan cmd;
 int policy=-1,forkAt=-1;Risks scores{};Vec mind;int mask=0,stop=steps,edits=0,acted=0,flag=0,change=0,order=0,free=0,affected=0,checks=0,possible=0,recovery=0,correct=0,pulse=0;
 double targetBrake=0;int yielding=0,firstCross=0,firstFollow=0,reachE=999,stalled=0,shadow=0,shadowStep=0,reactCross=0,independent=0,enterR=999,enterC=999,brakes=0,crossed=0;double emergency=0,rm=0;string path="";
};
int main(int argc,char**argv){
 if(argc!=4)return 2;
 int suite=atoi(argv[1]),n=atoi(argv[2]),seed=atoi(argv[3]);mt19937 rng(seed);
 Forest model("forest.txt");
 if(suite<73||suite>84)return 3;
 auto un=[&](double lo,double hi){return uniform_real_distribution<double>(lo,hi)(rng);};
 cout<<setprecision(10)<<"seed,suite,case,mode,stop,mask,minEF,minER,minEC,minFR,minFC,minRC,passed,progress,hard,reactR,edit,action,peak,rerank,order,active,affected,checks,possible,backup,correction,pulse,R,C,shadow,shadowStep,crossBrake,independent,firstCross,firstFollow,reachE,stalled,at,e,p,b,n,choice,sequence\n";
 for(int id=0;id<n;id++){
  double v=un(9,16),u=un(5,11),t=un(2,3.7),d=t*v;
  int block=(suite-73)/4;
  int angle[]={81,99,76,104,71,109}, delay[]={8,11,9,12,10,8};
  Road g{d,angle[2*block+(suite-1)%2]*M_PI/180};
  Truth z{suite,int(un(3,14)),int(un(3,14)),un(0,4),un(.5,1.9),un(.5,1.7),v+un(-.5,2),u,un(4,6.2),un(.85,1.55),un(2.2,3.9),un(.55,1.35)};
  double start=-(t+un(-.72,1.45))*u;
  Cars cars={Vehicle{0,0,v,0},Vehicle{d+un(10,21),0,v-un(-1,2),0},Vehicle{-un(16,36),0,z.rv,0},Vehicle{d+start*cos(g.theta),start*sin(g.theta),u,g.theta}};
  if(getenv("ONLY")&&id!=atoi(getenv("ONLY")))continue;
  Run init{};init.cmd.d=delay[2*block+(suite-1)%2];
  for(auto &x:cars){x.x-=1.6*x.v*cos(x.h);x.y-=1.6*x.v*sin(x.h);}
  for(int j=0;j<20;j++){
    init.obs.push_back(cars);auto a=z.traffic(cars,g);init.q.push_back(a);
    cars[R].step(j>=z.lr?init.q[j-z.lr].r:0,0);cars[E].step(0,0);cars[F].step(0,0);cars[C].step(j>=z.lc?init.q[j-z.lc].c:0,g.theta);
    for(double l:gaps(cars))if(l<=0)throw runtime_error("contact before control");
  }
  init.obs.push_back(cars);init.mind=gaps(cars);
  array<Run,modes> runs;for(auto&v:runs)v=init;
  for(int j=0;j<steps;j++){
   map<string,Decision> cache;
   for(int m=0;m<modes;m++){
    auto &r=runs[m];
    if(m!=0&&m!=15&&m!=37&&m!=55&&m!=56&&m!=57&&m!=62&&m<70)continue;
    auto s=r.obs.back();
    if(j%5==0&&j+r.cmd.d<steps&&m!=0&&!r.mask){
      auto key=r.path+(r.cmd.commit?"1":"0");
      if(r.yielding)key+=std::to_string(r.forkAt)+"_"+std::to_string(r.targetBrake);
      if(!cache.count(key))cache[key]=plan(r.obs,r.cmd,g,j);
      auto &a=cache.at(key);
      int mode=m, extra=0;
      if(m>=55){
        const int base=(m==63||(m>=65&&m<70))?1:15, proceed=(m==63||(m>=65&&m<70))?53:37;
        if(r.policy<0&&a.id[proceed]!=a.id[base]){
          if(a.id[proceed]!=18||!a.cmd[proceed].commit||s[C].v<.1)throw runtime_error("unexpected fork");
          r.scores=model.run(observed(r.obs,g,r.cmd,a.id[base]));
          r.forkAt=j;
          if(m<70) r.policy=choose(m,r.scores)?proceed:base;
          else{
            bool go=choose(56,r.scores);
            int rule=(m==70||m==74||m==75)?55:m==71?57:m==72?62:-1;
            if(go && (rule<0||!choose(rule,r.scores))) extra=yieldOption(s,r.cmd,j,g);
            r.policy=go&&!extra?proceed:base;
            if(m!=74) r.yielding=extra;
            if(extra&&m!=75)r.targetBrake=weakest(s,r.cmd,j,g,2.*extra);
          }
        }
        mode=r.policy<0?base:r.policy;
      }
      // Maintain the original stopping trajectory until C has cleared
      // both vehicle footprints. Resume as soon as it has cleared; issue
      // only the next 0.4 s and keep the actual command delay.
      if(r.yielding){
        double zone=2.30+.925*(1.+fabs(cos(g.theta)))/sin(g.theta);
        bool clear=axial(s[C],g)>zone+.30;
        if(!clear)extra=r.yielding;
        else {
          r.targetBrake=0.;Cars z=s;Plan q=r.cmd;
          for(int l=0;l<q.d;l++){
            q.apply(z,j+l);z[F].step(-4.,0.);
          }
          double front=z[F].x-z[E].x-4.60;
          // Commands -1, -2 denote recovery power and cruise, positive values brake.
          double margin=front-2.-1.4*z[E].v+(z[F].v*z[F].v-z[E].v*z[E].v)/8.;
          extra=margin<0.?3:margin<2.?1:(z[E].v+.8<r.obs.front()[E].v?-1:-2);
        }
      }
      Plan cachedQueue=r.cmd;r.cmd=a.cmd[mode];int k=a.id[mode];if(extra){
       r.cmd=cachedQueue;
       bool smooth=(r.targetBrake>0 && extra>0);
       double demand=smooth?r.targetBrake:extra==-2?0.:2.*extra;
       for(int l=0;l<5;l++)r.cmd.b[j+r.cmd.d+l]=demand;
       r.cmd.commit=false;k=smooth?43:extra<0?(extra==-1?42:18):18+extra;
      }
      r.edits+=k!=a.id[1];r.acted+=k!=18;r.flag+=a.flagged;r.change+=a.change;r.free+=a.free;r.order+=a.order;r.checks++;r.affected+=a.affected;r.possible+=a.possible;r.recovery+=a.backup[mode]!=0;
      r.correct+=k/6==0||k/6==6;r.pulse+=k%6>=4;
      r.path+=char('A'+k);
    }
    auto a=z.traffic(s,g);r.q.push_back(a);
    if(!r.mask){
      r.brakes+=a.r<-.1;
      r.reactCross+=a.c<-.1;
      auto test=s;test[C].y=-500;
      r.independent+=a.r+1e-6<z.traffic(test,g).r;
    }double ar=r.q[20+j-z.lr].r;
    s[R].step(ar,0);s[C].step(r.q[20+j-z.lc].c,g.theta);
    s[F].step(-z.brake*(j*dt>=z.on&&j*dt<z.on+z.dur),0);
    r.cmd.apply(s,j);
    if(abs(s[E].y)+2.3*abs(sin(s[E].h))+.925*abs(cos(s[E].h))>3.65001)throw runtime_error("offroad");
    if(!r.mask){
      if(r.independent&&r.firstCross==0)r.firstCross=j+1;
      if(r.brakes&&r.firstFollow==0)r.firstFollow=j+1;
      if(s[E].x>=d+3.4)r.reachE=min(r.reachE,j+1);
      if(s[E].v<.1)r.stalled++;
    }
    if(!r.mask && s[R].x>=d)r.enterR=min(r.enterR,j+1);
    if(!r.mask&&axial(s[C],g)>=0)r.enterC=min(r.enterC,j+1);
    if(!r.mask){r.emergency=max(r.emergency,(r.obs.back()[E].v-s[E].v)/dt);r.rm=min(r.rm,ar);
    auto v=gaps(s);
    for(int p=0;p<6;p++){r.mind[p]=min(r.mind[p],v[p]);if(v[p]<=0)r.mask|=1<<p;}
    if(r.mask)r.stop=j+1;
    }else{
     auto v=gaps(s);for(int p=0;p<3;p++)if(v[p]<=0){
       r.shadow|=1<<p;if(!r.shadowStep)r.shadowStep=j+1;
     }
    }
    if(getenv("TRACE")&&(j<r.stop)){
      cerr<<setprecision(14)<<labels[m]<<","<<j+1<<","<<r.path<<","<<r.cmd.a<<","<<d-s[E].x<<","<<s[E].y<<","<<s[E].v<<","<<d-s[R].x<<","<<s[R].v<<","<<ar<<","<<-axial(s[C],g)<<","<<s[C].v<<","<<a.c<<","<<gap(s[R],s[C])<<","<<gap(s[E],s[R])<<","<<r.mask<<","<<s[F].x-d<<","<<s[F].v<<","<<s[E].h<<","<<g.theta<<","<<r.cmd.d<<","<<r.policy<<"\n";
    }
    r.obs.push_back(s);
   }
  }
  for(int m=0;m<modes;m++){
    if(m!=0&&m!=15&&m!=37&&m!=55&&m!=56&&m!=57&&m!=62&&m<70)continue;
    auto &r=runs[m];double x=r.obs[20+r.stop][E].x;
    cout<<seed<<","<<suite<<","<<id<<","<<labels[m]<<","<<r.stop<<","<<r.mask;
    for(auto v:r.mind)cout<<","<<v;
    cout<<","<<(x>=d+3.4&&!r.mask)<<","<<x<<","<<r.emergency<<","<<r.rm;
    for(int v:{r.edits,r.acted,r.flag,r.change,r.order,r.free,r.affected,r.checks,r.possible,r.recovery,r.correct,r.pulse,r.enterR,r.enterC,r.shadow,r.shadowStep,r.reactCross,r.independent,r.firstCross,r.firstFollow,r.reachE,r.stalled})cout<<","<<v;
    cout<<","<<r.forkAt;for(auto v:r.scores)cout<<","<<v;cout<<","<<r.policy;cout<<","<<r.path<<"\n";
  }
 }
}
