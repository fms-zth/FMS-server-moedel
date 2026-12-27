#include <hip/hip_runtime.h>
// One CTA per expert, including the final remote sentinel. For short
// inputs, redundant local counts cost less than cross-CTA coordination.
__global__ __launch_bounds__(256) void align_small(const int *ids,int n,int b,
                 int *sorted,int *experts,int *total,int capacity) {
    int t=threadIdx.x,lane=t%64,wave=t/64,e=blockIdx.x;
    __shared__ int count[64], offsets[64],start,used;
    if(t<64) count[t]=0;
    int parts=(n+63)/64;
    unsigned long long bits[10];
    __syncthreads();
    #pragma unroll
    for(int j=0;j<10;++j){
        int k=j*256+t;
        int id=k<n ? ids[k] : 65;
        if(id<0)id=64;
        if(id<e)atomicAdd(count+id,1);
        auto m=__ballot(id==e);
        bits[j]=m;
        if(!lane)offsets[j*4+wave]=__popcll(m);
    }
    __syncthreads();
    if(t<64){
        int a=((count[t]+b-1)/b)*b;
        int u=t<parts?offsets[t]:0;
        int orig=u;
        #pragma unroll
        for(int j=1;j<64;j*=2){
            int p=__shfl_up(a,j,64),q=__shfl_up(u,j,64);
            if(t>=j){a+=p;u+=q;}
        }
        if(t<parts) offsets[t]=u-orig;
        if(t==63){start=a;used=u;}
    }
    __syncthreads();
    int rounded=((used+b-1)/b)*b;
    if(!t && e==64)*total=start+rounded;
    for(int i=t;i<rounded/b;i+=256)experts[start/b+i]=e==64?-1:e;
    for(int i=start+used+t;i<(e==64?capacity:start+rounded);i+=256)sorted[i]=n;
    #pragma unroll
    for(int j=0;j<10;++j){
        auto mask=bits[j];
        if((mask>>lane)&1) sorted[start+offsets[j*4+wave]+__popcll(mask&((1ull<<lane)-1))]=j*256+t;
    }
    return;
}
extern "C" int launch_align(const int* ids,int n,int b,int *sorted,int *experts,int *total,int cap,hipStream_t stream){
    align_small<<<65,256,0,stream>>>(ids,n,b,sorted,experts,total,cap);
    return hipGetLastError();
}
