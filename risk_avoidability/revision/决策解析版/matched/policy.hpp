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
 switch(mode){
    case 55:return better || (e>=.10&&p<.05);
    case 56:return better || e>=.10;
    case 57:return better || (e>=.10&&candidate<.05);
    case 58:return better;
    case 59:return ref+e>candidate+1.e-10;
    case 60:return better || (e>=.10&&p<.02);
    case 61:return better || (e>=.10&&p<.10);
    case 62:return better || (e>=.10&&std::max(0.,candidate-ref)<.05);
    case 63:return better || (e>=.10&&p<.05);
    case 64:return better || (e>=.10&&candidate<.08);
 }
 throw std::runtime_error("invalid policy");
}
