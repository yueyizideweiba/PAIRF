// CPU and CUDA implementations share the same quadrature rule.
// One worker owns an entire actor/action/origin tuple.
#include <cmath>
#ifdef __CUDACC__
#define DEVICE __device__
#else
#define DEVICE
#endif

DEVICE double rectangle(double x,double y,double l,double w,const double *p,
                        const double *rule,int n,bool fixed){
    // X = x+sx*U, Y = y+b*U+d*V for independent standard normal U,V.
    double sx=p[2],b=p[3],d=p[4],sy=p[5];
    if(fabs(x)>l+8*sx || fabs(y)>w+8*sy) return 0.;
    double sum=0.;
    if(fixed){ // Eq. 18. Keep the raw cubature until after mixture aggregation.
        for(int i=0;i<n;i++){
            double u=(l*rule[2*i]-x)/sx;
            if(fabs(u)>9.) continue;
            for(int j=0;j<n;j++){
                double v=(w*rule[2*j]-y-b*u)/d;
                sum+=rule[2*i+1]*rule[2*j+1]*exp(-.5*(u*u+v*v));
            }
        }
        return sum*l*w/(6.283185307179586*sx*d);
    }
    if(fabs(x)+8*sx<l && fabs(y)+8*sy<w) return 1.;
    // Stable conditional integral; truncate the standardized longitudinal interval at eight sigma.
    double lo=fmax(-8.,(-l-x)/sx),hi=fmin(8.,(l-x)/sx);
    for(int i=0;i<n;i++){
        double u=.5*((hi-lo)*rule[2*i]+hi+lo);
        double z=fabs(y+b*u),f=.7071067811865475/d;
        sum+=rule[2*i+1]*exp(-.5*u*u)*(erfc((z-w)*f)-erfc((z+w)*f));
    }
    return fmin(1.,sum*(hi-lo)*.25*.3989422804014327);
}

DEVICE void solve(int id,const double* s,const double* g,const double* a,
                  const double* rule,const double* wt,double* out,
                  int G,int A,int K,int T,int n,int method){
    int h=id/G, i=h/A;
    double gx=g[2*(id%G)], gy=g[2*(id%G)+1],score=0.,overflow=0.;
    for(int t=0;t<T;t++){
        double xx=gx+a[h*T+t], mass[5]={};
        for(int k=0;k<K;k++){
            const double *p=s+((i*K+k)*T+t)*13;
            double x=p[0]-xx, y=p[1]-gy;
            if(method==0){ // Fan et al., Eq. 21. Fixed candidate ego path.
                mass[0]+=p[6]*exp(-(x*x+y*y)/18.);
                continue;
            }
            if(fabs(x)>p[7]+fabs(p[9])+fabs(p[11])+8*p[2] ||
               fabs(y)>p[8]+fabs(p[10])+fabs(p[12])+8*p[5]) continue;
            for(int j=0;j<5;j++){
                double m=j==0?0.:(j<=2?1.:-1.),v=j==0?0.:(j%2?1.:-1.);
                mass[j]+=p[6]*rectangle(x+m*p[9]+v*p[11],y+m*p[10]+v*p[12],
                                        p[7],p[8],p,rule,n,method==1);
            }
        }
        if(method==0) score=fmax(score,wt[t]*mass[0]);
        else{
            double free=1.;
            for(int j=0;j<5;j++){
                overflow+=(mass[j]>1.000001);
                free*=fmax(0.,1.-mass[j]);
            }
            score+=wt[t]*(1.-free)/fmax(1.e-15,free);
        }
    }
    out[2*id]=method==0?score:-expm1(-score);
    out[2*id+1]=overflow;
}
#define ARGS const double* s,const double* g,const double* a,const double* rule,const double* wt,double* out,int B,int G,int A,int K,int T,int n,int method
#ifdef __CUDACC__
__global__ void run(ARGS){
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if(id<B*G*A) solve(id,s,g,a,rule,wt,out,G,A,K,T,n,method);
}
extern "C" int compute(ARGS,cudaStream_t stream){
    run<<<(B*G*A+127)/128,128,0,stream>>>(s,g,a,rule,wt,out,B,G,A,K,T,n,method);
    return cudaGetLastError();
}
#else
extern "C" int compute(ARGS,void*){
    for(int id=0;id<B*G*A;id++) solve(id,s,g,a,rule,wt,out,G,A,K,T,n,method);
    return 0;
}
#endif
