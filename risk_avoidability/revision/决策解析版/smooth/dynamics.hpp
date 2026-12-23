#pragma once
#include <cmath>
#include <array>
#include <algorithm>
#include <vector>
using namespace std;
constexpr double dt=.08;
constexpr int steps=113, cycle=5, MAXT=170;
enum {E,F,R,C};
using Vec=array<double,6>;
using Pred=array<double,3>;
struct Vehicle{
 double x,y,v,h;
 void step(double a,double hd){
  double vn=max(0.,v+dt*a),d=.5*dt*(vn+v);
  x+=d*cos(.5*(hd+h));y+=d*sin(.5*(hd+h));v=vn;h=hd;
 }
};
using Cars=array<Vehicle,4>;
struct Road{double line,theta;};
double axial(const Vehicle&c,const Road&g){return c.y/sin(g.theta);}
double gap(const Vehicle&a,const Vehicle&b){
 double dx=b.x-a.x,dy=b.y-a.y, co=fabs(cos(a.h-b.h)),si=fabs(sin(a.h-b.h));
 double l=2.30*(1+co)+.925*si,w=.925*(1+co)+2.30*si;
 auto on=[&](double h){double s=sin(h),c=cos(h);return max(fabs(c*dx+s*dy)-l,fabs(c*dy-s*dx)-w);};
 return max(on(a.h),on(b.h));
}
Vec gaps(const Cars&v){return {gap(v[0],v[1]),gap(v[0],v[2]),gap(v[0],v[3]),gap(v[1],v[2]),gap(v[1],v[3]),gap(v[2],v[3])};}
double eta(double d,double v){return d/max(v,.4);}
struct Plan{
 int d;double a=0;bool commit=false;
 array<double,MAXT> b={},h={};
 void apply(Cars&v,int j){a+=clamp(b[j]-a,-1.6,1.6);v[E].step(-a,h[j]);}
};
struct Reaction{double r,c;};
double stop(double d,double v,double lim){return -min(lim,.5*v*v/max(.2,d-3.8));}
double score(double g){return g<=0?1.:max(0.,.5-g/3);}
double braking(double d,double v,double vl,double time,double b){
 double s=2+max(0.,time*v+v*(v-vl)/sqrt(8*b));
 return clamp(1.8*(1-pow(s/max(.2,d-4.6),2)),-b,1.8);
}
constexpr int modes=76;
const char* labels[modes]={"hold","ego","drop","mean","tail","guard","split","level","paired","short","rigid","single","late","gate","excess","stop","reserve","absolute","release","half","window","isolated","strict","budget","verified","verifiedFree","verifiedAbs","clear0","clear5","clear10","free0","free5","free10","through0","through","through1","throughFree0","throughFree","throughFree1","both","soft","softAbs","softTime","slot","slotFree","slotWide","slotWideFree","slotPoint","slotPointFree","solo","soloFree","soloAbs","soloCheck","soloCheckFree","wideAbs","pairedGate","dropGate","absGate","directDelta","totalRisk","gate02","gate10","netGate","pairedEgo","legacy","egoDrop","egoAbs","egoNet","ego01","ego05","safeGate","safeAbs","safeNet","safeAny","oneCycle","discrete"};
