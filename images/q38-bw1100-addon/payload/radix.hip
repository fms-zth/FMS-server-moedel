#include <hip/hip_runtime.h>
// BW1101 wave64. One CTA per row, no temporary buffers or host metadata reads.
__device__ inline unsigned key(float v) {
    unsigned b=__float_as_uint(v);
    if (!(b<<1)) b=0;
    return b ^ ((b>>31) ? ~0u : 0x80000000u);
}
__device__ inline int inclusive(int a,int lane){
    #pragma unroll
    for(int i=1;i<64;i*=2){
        int b=__shfl_up(a,i,64);
        if(lane>=i) a+=b;
    }
    return a;
}
template<int T>
__global__ __launch_bounds__(T) void select512(const float* __restrict__ x,const int* lens,const int* starts,int* out,long stride,int width){
    const int r=blockIdx.x, t=threadIdx.x, w=t/64, lane=t%64;
    const int first=starts?starts[r]:0;
    const int n=max(0,min(lens[r],width-first));
    out+=r*512;
    if(n<=512){
        for(int i=t;i<512;i+=T) out[i]=i<n?i:-1;
        return;
    }
    x+=stride*r+first;
    __shared__ int hist[256*8], group[16], ties[16], left;
    __shared__ unsigned cut;
    if(!t){cut=0;left=512;}
    __syncthreads();
    unsigned mask=0;
    for(int shift=24;shift>=0;shift-=8){
        unsigned prefix=cut;
        int k=left;
        for(int i=t;i<2048;i+=T) hist[i]=0;
        __syncthreads();
        for(int i=t;i<n;i+=T){
            unsigned a=key(x[i]);
            if((a&mask)==prefix) atomicAdd(hist+(((a>>shift)&255)*8+(t&7)),1);
        }
        __syncthreads();
        int c=0,end=0;
        if(t<256){
            #pragma unroll
            for(int i=0;i<8;i++) c+=hist[(255-t)*8+i];
            end=inclusive(c,lane);
            if(lane==63) group[w]=end;
        }
        __syncthreads();
        if(t<256){
            for(int i=0;i<w;++i) end+=group[i];
            if(end>=k && end-c<k){cut=prefix|((255u-t)<<shift);left=k-(end-c);}
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    // Compute per-wave counts; ties consume the remaining quota in column order.
    const int span=((n+T-1)/T)*64;
    int start=span*w, stop=min(n,start+span);
    int ne=0,ng=0;
    for(int i=start;i<stop;i+=64){
        unsigned a=i+lane<n?key(x[i+lane]):0;
        ne+=__popcll(__ballot(a==cut));
        ng+=__popcll(__ballot(a>cut));
    }
    if(!lane){ties[w]=ne;group[w]=ng;}
    __syncthreads();
    int prior=0,base=0;
    for(int i=0;i<w;++i){prior+=ties[i];base+=group[i];}
    base+=min(prior,left);
    int quota=max(0,left-prior);
    unsigned long long lower=(1ull<<lane)-1;
    for(int i=start;i<stop;i+=64){
        unsigned a=i+lane<n?key(x[i+lane]):0;
        auto eq=__ballot(a==cut);
        bool keep=(a>cut)||(a==cut && int(__popcll(eq&lower))<quota);
        auto sel=__ballot(keep);
        if(keep) out[base+__popcll(sel&lower)]=i+lane;
        quota-=__popcll(eq);
        base+=__popcll(sel);
    }
}
extern "C" int launch(const float* x,const int* n,const int* b,int* y,long stride,int width,int rows,hipStream_t stream){
    if(rows<128) select512<1024><<<rows,1024,0,stream>>>(x,n,b,y,stride,width);
    else select512<256><<<rows,256,0,stream>>>(x,n,b,y,stride,width);
    return hipGetLastError();
}
