#pragma once
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>
#include "dynamics.hpp"
using Features=std::array<double,27>;
using Risks=std::array<double,4>;
struct Forest{
 struct Node{int f,l,r;double cut; Risks p;};
 std::vector<Node> tree;
 std::vector<int> roots;
 explicit Forest(const char*path){
    std::ifstream in(path);int n,k;
    if(!(in>>n>>k))throw std::runtime_error("missing forest");
    tree.resize(n);int open=0;
    for(int i=0;i<n;i++){
      if(!open){roots.push_back(i);open=1;}
      auto& t=tree[i];
      if(!(in>>t.f>>t.l>>t.r>>t.cut))throw std::runtime_error("node");
      open+=t.f<0?-1:1;
      for(double& v:t.p)if(!(in>>v))throw std::runtime_error("value");
    }
    if(open||int(roots.size())!=k)throw std::runtime_error("tree count");
 }
 Risks run(const Features&f)const{
    Risks out{};
    for(int i:roots){
      while(tree[i].f>=0){const auto &t=tree[i]; i+=float(f[t.f])<=t.cut?t.l:t.r;}
      for(int k=0;k<4;k++)out[k]+=tree[i].p[k];
    }
    for(auto&v:out)v/=roots.size();
    return out;
 }
};
Features observed(const vector<Cars>&obs,Road road,const Plan&cmd,int code){
 auto& s=obs.back();
 double de=road.line-s[E].x,dc=-axial(s[C],road),dr=road.line-s[R].x;
 double v=s[E].v,c=s[C].v,r=s[R].v;
 auto acc=[&](int i,int l){return (s[i].v-obs[obs.size()-l-1][i].v)/(dt*l);};
 double te=de/v,tc=dc/c,tr=dr/std::max(r,.4),gap=dr-de-4.6;
 double t0=dc/std::max(.4,obs[obs.size()-21][C].v);
 return {double(abs(code/6-3)),double(code%6),de,dc,dr,v,c,r,cmd.d*dt,
 acc(R,1),acc(R,5),acc(C,1),acc(C,5),acc(C,20),acc(C,1)-acc(C,5),
 te,tc,tr,tr-tc,tr-te,tc-te,gap,v-r,gap+(v*v-r*r)/9.-r,
 dc+c*c/(2*std::min(acc(C,5),-.01)),t0,tr-t0};
}
// First disagreement only. For subsequent steps the selected controller is
// evaluated on its own new observations and queued commands.
bool choose(int mode,const Risks&z){
 double e=z[0],p=z[1],b=z[2],common=z[3];
 double candidate=common+p,ref=common+b;
 bool better=ref>candidate+1.e-10;
 bool request=better || e>=.05;
 switch(mode){
    case 55:case 63:return request && p<.05;
    case 56:case 65:return request;
    case 57:case 66:return request && candidate<.05;
    case 58:return better;
    case 59:return ref+e>candidate+1.e-10;
    case 60:case 68:return request&&p<.01;
    case 61:case 69:return request&&p<.10;
    case 62:case 67:return request&&std::max(0.,candidate-ref)<.05;
    case 64:return better || (e>=.10&&p<.05);
 }
 throw std::runtime_error("invalid policy");
}

// A veto must have a physically feasible alternative at the first fork.
// Both stopping trajectories use current measured motion and the outstanding
// queue. The follower coasts for 1.6 seconds after brake onset then brakes at
// 3.5 m/s^2. It is only a test model, never a command to the actual follower.
int yieldOption(const Cars&now,const Plan&queue,int j,Road road){
    double z=2.30+.925*(1.+fabs(cos(road.theta)))/sin(road.theta);
    for(int level=1;level<=3;++level){
        Cars s=now;Plan q=queue;
        bool ok=true;
        for(int h=0;h<100;h++){
           int t=j+h;
           if(t>=MAXT){ok=false;break;}
           if(h>=q.d)q.b[t]=2.*level;
           q.apply(s,t);
           s[R].step(h<q.d+20?0.:-3.5,0);
           if(gap(s[E],s[R])<1.5||s[E].x>=road.line-z-.6){ok=false;break;}
           if(s[E].v<.01&&s[R].v<.01)break;
        }
        if(ok&&s[E].v<.01&&s[R].v<.01)return level;
    }
    return 0;
}

// Move the predicted resting point closer to the upstream boundary.
// Motion is longitudinal, so smaller braking increases the space behind E.
double weakest(const Cars& now,const Plan& queue,int j,Road road,double hi){
 double lo=0.;
 const double edge=road.line-2.30-.925*(1.+fabs(cos(road.theta)))/sin(road.theta)-.60;
 for(int it=0;it<28;it++){
    Plan q=queue;Cars s=now;double b=(lo+hi)*.5;
    for(int h=0;h<100 && j+h<MAXT && s[E].v>.0001;h++){
       if(h>=q.d)q.b[j+h]=b;
       q.apply(s,j+h);
    }
    if(s[E].v>.0001||s[E].x>=edge)lo=b;
    else hi=b;
 }
 return hi;
}
