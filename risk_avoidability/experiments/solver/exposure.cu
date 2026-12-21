// One thread per (actor, command, mode, query). The same draw is reused over time.
#include <cuda_runtime.h>
__global__ void evaluate(const float *s,const float *z,const float *g,const float *w,
                         float *out,int m,int steps,int n,int count){
    int a=blockIdx.x*blockDim.x+threadIdx.x;
    if(a>=count)return;
    int j=a%m;
    s+=16*steps*(a/m);
    float dx=g[2*j],dy=g[2*j+1],sum=0.f;
    unsigned hit=0;
    for(int t=0;t<steps;++t,s+=16){
        float x=s[0]-dx, y=s[1]-dy;
        // Only skip where every draw is beyond 6 times the physical half-support.
        if(fabsf(x)>5*s[7]+s[12] || fabsf(y)>5*s[8]+s[13])continue;
        float part=0.f;
        for(int i=0;i<n;++i){
            float u=x+s[2]*z[2*i]+s[3]*z[2*i+1],v=y+s[15]*z[2*i]+s[6]*z[2*i+1];
            float rx=fabsf(u)/s[7],ry=fabsf(v)/s[8];
            float ro=fabsf(u*s[5]+v*s[4])/s[9],rp=fabsf(u*s[4]-v*s[5])/s[10];
            float r=fmaxf(fmaxf(rx,ry),fmaxf(ro,rp));
            part+=exp2f(-r*r);
            if(r<=1.f)hit|=1u<<i;
        }
        sum+=w[t]*part;
    }
    float f=s[-5]/n;
    out[2*a]=f*__popc(hit);
    out[2*a+1]=f*sum;
}
extern "C" int compute(const float *s,const float *z,const float *g,const float *w,
    float *out,int m,int steps,int n,int count,cudaStream_t stream){
    evaluate<<<(count+127)/128,128,0,stream>>>(s,z,g,w,out,m,steps,n,count);
    return cudaGetLastError();
}
