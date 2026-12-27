import triton
import triton.language as tl
import torch

_seen=set()

@triton.jit
def _winner(Loc,Src,Dst,N,Cap,D:tl.constexpr,W:tl.constexpr,B:tl.constexpr,Inverse:tl.constexpr):
    pid=tl.program_id(0)
    c=tl.arange(0,W)
    # An inverse search is cheap for the tiny ring buffer. For a large
    # compressed store, elect one writer per destination among source rows.
    if Inverse:
        dest=pid
    else:
        dest=tl.load(Loc+pid)
        dest=tl.minimum(tl.maximum(dest,0),Cap-1)
    # Long runs usually finish in the same handful of ring slots.
    # A hit in the final wave is already globally last. Other slots
    # still need a full reduction, including partial sequences.
    if Inverse and B>=1024:
        tail=N-64+tl.arange(0,64)
        z=tl.load(Loc+tail)
        z=tl.minimum(tl.maximum(z,0),Cap-1)
        hit=tl.max(tl.where(z==dest,tail,-1),0)
        if hit>=0:
            val=tl.load(Src+hit*D+c,mask=c<D,other=0)
            tl.store(Dst+dest*D+c,val,mask=c<D)
            return
    i=tl.arange(0,B)
    j=tl.load(Loc+i,mask=i<N,other=0)
    j=tl.minimum(tl.maximum(j,0),Cap-1)
    last=tl.max(tl.where((i<N)&(j==dest),i,-1),0)
    if Inverse:
        if last<0:
            return
    else:
        if last!=pid:
            return
    value=tl.load(Src+last*D+c,mask=c<D,other=0)
    tl.store(Dst+dest*D+c,value,mask=c<D)

def scatter(dst,loc,src):
    n=loc.numel()
    if not n:return
    cap=dst.shape[0]
    inv=cap<=64
    width=dst[0].numel()
    assert dst.is_contiguous() and n<=32768 and cap>0
    _winner[(cap if inv else n,)](loc.contiguous(),src.contiguous(),dst,n,cap,width,triton.next_power_of_2(width),triton.next_power_of_2(n),inv,num_warps=4 if inv else 2)
    key=(width,n,cap,inv,torch.cuda.is_current_stream_capturing())
    if key not in _seen and len(_seen)<28:
        print('RSI tail KV',key,flush=True)
        _seen.add(key)
