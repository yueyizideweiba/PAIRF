// Shared Sobol sample trajectories, first-entry weights by braking/steering action
#include <cmath>
#include <algorithm>
#include <vector>
struct Body { double x,y,c,s,L,W; };
double gap(const Body &x,const Body &y){
    double dx=x.x-y.x,dy=x.y-y.y;
    double c=std::abs(x.c*y.c+x.s*y.s),s=std::abs(x.c*y.s-x.s*y.c);
    return std::max({std::abs(dx*x.c+dy*x.s)-x.L-y.L*c-y.W*s,
                     std::abs(dx*x.s-dy*x.c)-x.W-y.W*c-y.L*s,
                     std::abs(dx*y.c+dy*y.s)-y.L-x.L*c-x.W*s,
                     std::abs(dx*y.s-dy*y.c)-y.W-x.W*c-x.L*s});
}
extern "C" void paired(int N,int K,int M,int T,int A,const double* avg,const double* chol,const double* weights,
    const double* draws,const double* dims,const Body* paths,double* scores,const int* valid){
  std::vector<Body> target(T);
  for(int i=0;i<N;++i){
    double L=.5*dims[3*i],W=.5*dims[3*i+1],h0=dims[3*i+2];
    for(int k=0;k<K;++k){
      int b=i*K+k;
      double mass=weights[b]/M;
      if(mass<=0)continue;
      for(int m=0;m<M;++m){
        double h=h0;
        for(int t=0;t<T;++t){
          const double *p=avg+2*(b*T+t),*r=chol+4*(b*T+t);
          double x=p[0]+r[0]*draws[2*m]+r[1]*draws[2*m+1];
          double y=p[1]+r[2]*draws[2*m]+r[3]*draws[2*m+1];
          if(t){
            double dx=x-target[t-1].x,dy=y-target[t-1].y;
            if(dx*dx+dy*dy>.01)h=std::atan2(dy,dx);
          }
          target[t]={x,y,std::cos(h),std::sin(h),L,W};
        }
        bool first=false,buffer=false;
        for(int j=0;j<A;++j){
          if(!valid[j] && j>0)continue;
          double d=1e6;
          for(int t=0;t<T;++t){
            auto &q=paths[j*T+t];
            auto &r=target[t];
            double far=L+W+q.L+q.W+.3;
            if(std::abs(q.x-r.x)>far||std::abs(q.y-r.y)>far)continue;
            d=std::min(d,gap(q,r));
            if(d<=0.)break;
          }
          if(j==0){first=d<=0;buffer=d<=.30;}
          double* row=scores+4*(i*A+j);
          if(d<=0.){row[0]+=mass;if(!first)row[2]+=mass;}
          if(d<=.30){row[1]+=mass;if(!buffer)row[3]+=mass;}
        }
      }
    }
  }
}
