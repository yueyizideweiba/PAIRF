#include <cuda_runtime.h>
__global__ void raster(const float *s,const float* z,const float* u,const float* g,float* result,int count){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=count)return;
 int t=blockIdx.y,idx=j+count*t;
 float dx=g[j*2]*u[2*t]+g[j*2+1]*u[2*t+1],dy=g[2*j]*u[2*t+1]-g[j*2+1]*u[t*2],e=0;
 for(int m=0;m<9;++m){
  const float *a=s+(75*m+t)*16;
  float x=a[0]-dx,y=a[1]-dy;
  if(fabsf(x)>6*a[7]+a[12]||fabsf(y)>6*a[8]+a[13])continue;
  float val=0;
  for(int i=0;i<256;i++){
   float h=x+a[2]*z[i*2]+a[3]*z[i*2+1],k=y+a[15]*z[i*2]+a[6]*z[i*2+1];
   float r=fmaxf(fmaxf(fabsf(h)/a[7],fabsf(k)/a[8]),fmaxf(fabsf(h*a[5]+k*a[4])/a[9],fabsf(h*a[4]-k*a[5])/a[10]));
   val+=exp2f(-r*r);
  }
  e+=val*a[11]/256.f;
 }
 result[idx]=e;
}
extern "C" int render(float*s,float*z,float*u,float*g,float*res,int count){
 raster<<<dim3((count+127)/128,75),128>>>(s,z,u,g,res,count);
 return cudaDeviceSynchronize();
}
