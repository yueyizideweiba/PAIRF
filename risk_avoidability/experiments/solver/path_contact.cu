// One warp per (translated origin, action, pair, mode), common standard scores through time.
#include <cuda_runtime.h>
__device__ unsigned occupied(const float *points,const float *first,float q,float r,int lane,int T,int n){
    // One mask bit per draw. A sample touching on several frames is counted only once.
    unsigned seen=0;
    for(int j=0;j<T;j++){
        const float *s=first+16*j;
        float x=s[0]-q,y=s[1]-r;
        if(fabsf(x)>s[12]||fabsf(y)>s[13])continue;
        float u=x*s[5]+y*s[4],v=x*s[4]-y*s[5];
        if(fabsf(u)>s[14]||fabsf(v)>s[10]+s[12]-s[7])continue;
        for(int i=lane;i<n;i+=32){
            unsigned bit=1u<<(i/32);
            if(seen&bit)continue;
            float a=points[2*(j*n+i)],b=points[2*(j*n+i)+1];
            float X=x+a*s[2]+b*s[3],Y=y+a*s[15]+b*s[6];
            if (fabsf(X)<=s[7] && fabsf(Y)<=s[8] &&
                fabsf(X*s[5]+Y*s[4])<=s[9] && fabsf(X*s[4]-Y*s[5])<=s[10])seen|=bit;
        }
    }
    return seen;
}
extern "C" __global__ void hit(const float *points,const float *state,const float *grid,
        int n,int T,int B,int G,int N,int K,float *out,float *added){
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=B*G*N*K)return;
    int lane=threadIdx.x%32;
    int g=id%G;
    float q=grid[g*2],r=grid[g*2+1];
    const float* first=state+(id/G)*T*16;
    unsigned seen=occupied(points,first,q,r,lane,T,n);
    if(added){
        int ref=((id/G)/(K*N)*N*K+(id/G)%K)*T*16;
        unsigned base=occupied(points,state+ref,q,r,lane,T,n);
        unsigned delta=__popc(seen & ~base);
        for(int d=16;d>0;d>>=1)delta+=__shfl_down_sync(0xffffffff,delta,d);
        if(lane==0)added[id]=delta*(first[11]/n);
    }
    unsigned count=__popc(seen);
    for(int d=16;d>0;d>>=1)count+=__shfl_down_sync(0xffffffff,count,d);
    if(lane==0)out[id]=count*(first[11]/n);
}
extern "C" int compute(const float *p,const float *s,const float *g,int n,int T,int B,int G,int N,int K,float *o,float *added, cudaStream_t stream){
    hit<<<(B*G*N*K+3)/4,128,0,stream>>>(p,s,g,n,T,B,G,N,K,o,added);
    return cudaGetLastError();
}
