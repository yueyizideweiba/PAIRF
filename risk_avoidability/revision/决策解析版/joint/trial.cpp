#include <iostream>
#include <fstream>
#include <stdexcept>
#include <random>
#include <map>
#include <iomanip>
#include "planner.hpp"
struct Truth{
 int world,lr,lc;double brake,on,dur,rv,cv,b,time,sight,buffer;
 Reaction traffic(const Cars&s,Road g)const{
   auto &e=s[E],&r=s[R],&c=s[C],&f=s[F];
   double dr=g.line-r.x,de=g.line-e.x,dc=-axial(c,g);
   double tr=eta(dr,r.v),te=eta(de,e.v),tc=eta(dc,c.v);
   auto law=[&](Vehicle l){
     double vl=l.v,v=r.v,h=l.x-r.x-4.6;
     if(world==33||world==35)return clamp((vl-v)*.58+.32*(h-1.8-v*time)+.045*(vl-v)*abs(vl-v),-b,2.);
     if(world==34||world==36)return clamp(.60*(vl-v)+.35*(min(rv,max(0.,(h-2)/time))-v),-b,1.8);
     if(world==17)return clamp(.52*(vl-v)+.24*(h-2-time*v)+.045*(vl-v)*fabs(vl-v),-b,2.);
     if(world==18)return clamp(.62*(vl-v)+.30*(h-1.9-time*v)+.05*(vl*vl-v*v)/max(3.,h),-b,2.);
     if(world==19)return clamp(.55*(vl-v)+1.85*tanh((h-2.-v*time)/5.),-b,1.75);
     if(world==20)return clamp(.53*(min(rv,max(0.,(h-2)/time))-v)+.52*(vl-v),-b,2.);
     if(world==13)return clamp((min(rv,sqrt(pow(time*b,2)+vl*vl+2*b*max(0.,h-2)) - time*b)-v)/.85,-b,1.9);
     if(world==14)return clamp(.43*(vl-v)+.35*(h-1.6-time*v)+.06*(vl*vl-v*v)/max(3.,h),-b,2.);
     if(world==15)return clamp(.4*(vl-v)+1.85*tanh((h-2.-v*time)/6.),-b,1.75);
     if(world==16)return clamp(.62*(min(rv,max(0.,(h-2)/time))-v)+.35*(vl-v)+.04*(vl-v)*abs(vl-v),-b,2.);
     if(world==0)return clamp(.48*(vl-v)+.32*(h-2.-time*v),-b,2.);
     if(world==9)return clamp(.6*(vl-v)+.30*(h-1.7-time*v)+.06*(vl-v)*fabs(vl-v),-b,2.);
     if(world==10)return clamp((min(rv,max(0.,(h-1.8)/time))-v)*.53+.65*(vl-v),-b,1.8);
     if(world==11)return clamp(.55*(vl-v)+.32*(h-1.8-time*v)+.036*(vl-v)*fabs(vl-v),-b,2.);
     if(world==12)return clamp((min(rv,max(0.,(h-1.8)/time))-v)*.56+.54*(vl-v),-b,1.8);
     if(world==3)return clamp(.5*(vl-v)+.42*(h-2.-time*v)+.045*(vl*vl-v*v)/max(4.,h),-b,1.65);
     if(world==4)return clamp((min(rv,vl+1.25*tanh((h-2.-time*v)/5.))+0.15*(vl-v)-v)/.63,-b,2.);
     if(world==1)return clamp((sqrt(pow(time*b,2)+vl*vl+2*b*max(0.,h-2))-time*b-v)/.7,-b,2.);
     return clamp(.8*(min(rv,max(0.,(h-2.)/time))-v)+.45*(vl-v),-b,2.);
   };
   double p=clamp((2.55-abs(e.y))/1.55,0.,1.);
   double ar=min((rv-r.v)*1.8,p*law(e)+(1-p)*law(f));
   bool hazard=dr>0&&tr<sight&&dc>-3.45&&c.v>.25&&abs(tr-tc)<buffer+2.8/max(3.,c.v);
   if(hazard)ar=min(ar,-min(b,r.v*r.v/max(.3,2*(dr-4.5-r.v*dt*lr))));
   if(dc<3.8&&dc>-3.8&&dr>0&&tr<sight)ar=min(ar,-min(b,r.v*r.v/max(.3,2*(dr-4.5-r.v*dt*lr))));
   double ready=(sqrt(c.v*c.v+4.6*max(0.,dc+3.6))-c.v)/2.3;
   bool conflict=de>-3.7&&te<ready+buffer*.65;
   bool again=dr>-3.7&&tr<ready+buffer*.65&&tr<sight+.7;
   if(world==2||world==4||world==34||world==36||world==18||world==20||world==14||world==16||world==10||world==12)again=dr>-3.4&&tr<ready+buffer&&tr<sight+.2;
   // Stop before the projected footprint of a horizontal car. Once inside,
   // clear the junction. The controller anticipates its own delayed response.
   double border=2.3+(.925+.925*fabs(cos(g.theta)))/sin(g.theta);
   double rem=dc-border-1.2-c.v*dt*lc;
   bool occupied=(de>-border&&de<border)||(dr>-border&&dr<border);
   bool yield=dc>border+.10&&(conflict||again||occupied);
   // Two profiles: after a waiting phase C can commit once entry is open.
   if(world>=19&&dc>border+.1&&dc<border+2.&&c.v>1.2&&!occupied&&te>ready+.8&&tr>ready+.8)yield=false;
   double ac=yield?-min(b,c.v*c.v/max(.10,2*rem)):clamp((cv-c.v)/.45,0.,2.3);
   if(yield&&rem<=.10)ac=-b;
   // An independent cross driver either brakes and yields as before, or
   // coasts toward the junction after an initial approach speed reduction.
   if(world>=35){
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
 Vec mind;int mask=0,stop=steps,edits=0,acted=0,flag=0,change=0,order=0,free=0,affected=0,checks=0,possible=0,recovery=0,correct=0,pulse=0;
 int firstCross=0,firstFollow=0,reachE=999,stalled=0,shadow=0,shadowStep=0,reactCross=0,independent=0,enterR=999,enterC=999,brakes=0,crossed=0;double emergency=0,rm=0;string path="";
};
int main(int argc,char**argv){
 if(argc!=4)return 2;
 int suite=atoi(argv[1]),n=atoi(argv[2]),seed=atoi(argv[3]);mt19937 rng(seed);
 auto un=[&](double lo,double hi){return uniform_real_distribution<double>(lo,hi)(rng);};
 cout<<setprecision(10)<<"seed,suite,case,mode,stop,mask,minEF,minER,minEC,minFR,minFC,minRC,passed,progress,hard,reactR,edit,action,peak,rerank,order,active,affected,checks,possible,backup,correction,pulse,R,C,shadow,shadowStep,crossBrake,independent,firstCross,firstFollow,reachE,stalled,sequence\n";
 for(int id=0;id<n;id++){
  double v=un(9,16),u=un(5,11),t=un(2,3.7),d=t*v;
  Road g{d,(suite==9?84:suite==10?96:suite==11?88:suite==12?94:suite==33?86:suite==34?94:suite==35?86:94)*M_PI/180};
  Truth z{suite,int(un(3,14)),int(un(3,14)),un(0,4),un(.5,1.9),un(.5,1.7),v+un(-.5,2),u,un(4,6.2),un(.85,1.55),un(2.2,3.9),un(.55,1.35)};
  double start=-(t+un(-.72,1.45))*u;
  Cars cars={Vehicle{0,0,v,0},Vehicle{d+un(10,21),0,v-un(-1,2),0},Vehicle{-un(16,36),0,z.rv,0},Vehicle{d+start*cos(g.theta),start*sin(g.theta),u,g.theta}};
  if(getenv("ONLY")&&id!=atoi(getenv("ONLY")))continue;
  Run init{};init.cmd.d=suite==9?8:suite==10?10:suite==11?9:suite==12?12:suite==33?9:suite==34?11:suite==35?9:11;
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
    if(m>1&&m!=15&&m!=16&&m!=18&&m!=28&&m!=31&&m<33)continue;
    auto s=r.obs.back();
    if(j%5==0&&j+r.cmd.d<steps&&m!=0&&!r.mask){
      auto key=r.path+(r.cmd.commit?"1":"0");
      if(!cache.count(key))cache[key]=plan(r.obs,r.cmd,g,j);
      auto &a=cache.at(key);
      r.cmd=a.cmd[m];int k=a.id[m];r.edits+=k!=a.id[1];r.acted+=k!=18;r.flag+=a.flagged;r.change+=a.change;r.free+=a.free;r.order+=a.order;r.checks++;r.affected+=a.affected;r.possible+=a.possible;r.recovery+=a.backup[m]!=0;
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
    if(getenv("TRACE")&&(j%5==0||r.mask)){
      cerr<<labels[m]<<","<<j+1<<","<<r.path<<","<<r.cmd.a<<","<<d-s[E].x<<","<<s[E].y<<","<<s[E].v<<","<<d-s[R].x<<","<<s[R].v<<","<<ar<<","<<-axial(s[C],g)<<","<<s[C].v<<","<<a.c<<","<<gap(s[R],s[C])<<","<<gap(s[E],s[R])<<","<<r.mask<<"\n";
    }
    r.obs.push_back(s);
   }
  }
  for(int m=0;m<modes;m++){
    if(m>1&&m!=15&&m!=16&&m!=18&&m!=28&&m!=31&&m<33)continue;
    auto &r=runs[m];double x=r.obs[20+r.stop][E].x;
    cout<<seed<<","<<suite<<","<<id<<","<<labels[m]<<","<<r.stop<<","<<r.mask;
    for(auto v:r.mind)cout<<","<<v;
    cout<<","<<(x>=d+3.4&&!r.mask)<<","<<x<<","<<r.emergency<<","<<r.rm;
    for(int v:{r.edits,r.acted,r.flag,r.change,r.order,r.free,r.affected,r.checks,r.possible,r.recovery,r.correct,r.pulse,r.enterR,r.enterC,r.shadow,r.shadowStep,r.reactCross,r.independent,r.firstCross,r.firstFollow,r.reachE,r.stalled})cout<<","<<v;
    cout<<","<<r.path<<"\n";
  }
 }
}
