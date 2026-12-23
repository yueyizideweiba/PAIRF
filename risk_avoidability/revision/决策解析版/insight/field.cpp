// Equation 5. World translations of an entire predicted ego path. Matched other
// trajectories are held fixed at their prediction for this action.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
extern "C" void exposure(int nr,int nc,double res,double x0,double y0,int nt,int n,const double *e,const double *o,const double *w,double *out) {
  const double L=4.79178/2.,W=1.082;
  vector<double> a(nr*nc);
  for(int j=0;j<n;j++) {
    fill(a.begin(),a.end(),0.);
    for(int k=0;k<3*nt;k++) {
      auto E=e+k%nt*3, O=o+(j*3*nt+k)*3;
      double X=O[0]-E[0],Y=O[1]-E[1], u=cos(E[2]),v=sin(E[2]),f=cos(O[2]),g=sin(O[2]);
      double U=1+abs(u*f+v*g),V=abs(u*g-v*f);
      double l=1/(L*U+W*V),h=1/(W*U+L*V);
      for(int i=0;i<nr;i++) {
        double dx=x0-i*res-X;
        if(abs(dx)>42.)continue;
        for(int b=0;b<nc;b++) {
          double dy=y0+b*res-Y;
          double q=max(max(abs(u*dx+v*dy),abs(f*dx+g*dy))*l,max(abs(u*dy-v*dx),abs(f*dy-g*dx))*h);
          if(q<7.)a[i*nc+b]+=w[k%nt]/3.*exp2(-q*q);
        }
      }
    }
    for(int k=0;k<nr*nc;k++)out[k]=max(out[k],a[k]);
  }
}
