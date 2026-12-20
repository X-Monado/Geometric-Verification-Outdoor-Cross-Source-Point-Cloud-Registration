// FP32 129x129 log-domain Sinkhorn. Keep torch 2.4 reduction order on sm70.
// One warp per row. The vector head and tail depend on the absolute row index.
#include <cuda_runtime.h>
#include <math.h>
constexpr int N=129;
constexpr unsigned MASK=0xffffffff;
__global__ void rows(const float *__restrict__ s,const float *__restrict__ v,
                     const float *__restrict__ mu,float *u, int nr){
  int l=threadIdx.x%32, r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if(r>=nr)return;
  s+=r*N; v+=r/N*N;
  int off=r&3, pre=(4-off)&3;
  int end=pre+((N-pre)&~3);
  int j=pre+4*l;
  float a[4];
  float m=-INFINITY;
  #pragma unroll
  for(int i=0;i<4;i++){
    a[i]=j<end?s[j+i]+v[j+i]:-INFINITY;
    m=fmaxf(m,a[i]);
  }
  float b=(l>=off && l<4 && off)?s[l-off]+v[l-off]:-INFINITY;
  float c=(end+l<N)?s[end+l]+v[end+l]:-INFINITY;
  m=fmaxf(m,fmaxf(b,c));
  #pragma unroll
  for(int d=1;d<32;d*=2)m=fmaxf(m,__shfl_xor_sync(MASK,m,d));
  float z=(expf(b-m)+expf(a[0]-m))+expf(c-m);
  #pragma unroll
  for(int i=1;i<4;i++)z+=expf(a[i]-m);
  #pragma unroll
  for(int d=1;d<32;d*=2)z+=__shfl_down_sync(MASK,z,d);
  if(!l)u[r]=mu[r]-(logf(z)+m);
}
// Four independent accumulators for a strided reduction. Column t owns
// entries t, t+4, ... of the row axis. Combine in order after summation.
__global__ void cols(const float *__restrict__ s,const float *__restrict__ u,
                     const float *__restrict__ nu,float *v, int nr){
  int t=threadIdx.y, l=threadIdx.x, c=blockIdx.x*32+l;
  __shared__ float slot[4][32];
  int q=(c<nr?c:0), base=q/N*N;
  s+=base*N+q%N; u+=base;
  float a[33],m=-INFINITY;
  #pragma unroll
  for(int i=0;i<33;i++){
    int j=i*4+t;
    a[i]=(j<N)?s[j*N]+u[j]:-INFINITY;
    m=fmaxf(m,a[i]);
  }
  slot[t][l]=m;
  __syncthreads();
  m=fmaxf(fmaxf(slot[0][l],slot[1][l]),fmaxf(slot[2][l],slot[3][l]));
  __syncthreads();
  float z=0;
  #pragma unroll
  for(int i=0;i<33;i++)z+=expf(a[i]-m);
  slot[t][l]=z;
  __syncthreads();
  if(!t && c<nr){
    z=((slot[0][l]+slot[1][l])+slot[2][l])+slot[3][l];
    v[c]=nu[c]-(logf(z)+m);
  }
}
extern "C" int normalize(const float *s,const float *mu,const float *nu,float *u,float *v,
                         int batch,int steps,cudaStream_t stream) {
  int nr=batch*N;
  for(int iter=0;iter<steps;iter++){
    rows<<<(nr+3)/4,128,0,stream>>>(s,v,mu,u,nr);
    cols<<<(nr+31)/32,dim3(32,4),0,stream>>>(s,u,nu,v,nr);
  }
  return (int)cudaGetLastError();
}

// Each packet bounds 64 reference points. A warp owns a query and completely
// evaluates the nearest box first. Then visit all boxes that could improve it.
__device__ __forceinline__ double boxgap(double v,double lo,double hi){
    return fmax(0.,fmax(lo-v,v-hi));
}
__device__ __forceinline__ double square3(double x,double y,double z){
    return __fma_rn(z,z,__fma_rn(y,y,__dmul_rn(x,x)));
}
__device__ __forceinline__ double querybox(const double *b, int n,int j,double x,double y,double z){
    if(j>=n)return INFINITY;
    return square3(boxgap(x,b[j],b[j+n*3]),boxgap(y,b[j+n],b[j+n*4]),boxgap(z,b[j+n*2],b[j+n*5]));
}
__device__ __forceinline__ double warpmin(double a){
    #pragma unroll
    for(int d=16;d;d>>=1)a=fmin(a,__shfl_xor_sync(MASK,a,d));
    return a;
}
__device__ __forceinline__ double packet(const double *p,int i,int l,double x,double y,double z){
    const double *v=p+i*192+l;
    return fmin(square3(x-v[0],y-v[64],z-v[128]),square3(x-v[32],y-v[96],z-v[160]));
}
__global__ void nn(const double *__restrict__ q,const double *__restrict__ p,
                   const double *__restrict__ bounds,double *out,int rows,int n){
    int l=threadIdx.x%32, r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(r>=rows)return;
    double x=q[3*r],y=q[3*r+1],z=q[3*r+2], best=INFINITY;
    int first=0;
    for(int j=l;j<n;j+=32){
        double d=querybox(bounds,n,j,x,y,z);
        if(d<best){best=d;first=j;}
    }
    double low=warpmin(best);
    int lane=__ffs(__ballot_sync(MASK,low==best))-1;
    first=__shfl_sync(MASK,first,lane);
    best=warpmin(packet(p,first,l,x,y,z));
    double answer=best;
    for(int i=0;i<n;i+=32){
        int j=i+l;
        double d=querybox(bounds,n,j,x,y,z);
        unsigned mask=__ballot_sync(MASK,d<=best && j<n && j!=first);
        while(mask){
            int k=__ffs(mask)-1;
            answer=fmin(answer,packet(p,i+k,l,x,y,z));
            mask&=mask-1;
        }
    }
    answer=warpmin(answer);
    if(!l)out[r]=answer;
}
extern "C" int nearest(const double *q,const double *p,const double *box,double *out,
                       int count,int blocks,cudaStream_t stream){
    nn<<<(count+3)/4,128,0,stream>>>(q,p,box,out,count,blocks);
    return (int)cudaGetLastError();
}
