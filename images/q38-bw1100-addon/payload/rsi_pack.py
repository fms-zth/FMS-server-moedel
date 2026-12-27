import torch,triton
import triton.language as tl
_seen=set()
@triton.jit
def _packed(K,V,Table,Req,Ids,Lens,Cu,A,B,Ks,Vs,R:tl.constexpr,T:tl.constexpr,H:tl.constexpr,D:tl.constexpr,Tile:tl.constexpr):
    row=tl.program_id(1)
    page=tl.program_id(0)
    head=tl.program_id(2)//(256//D)
    ch=tl.program_id(2)%(256//D)
    i=page*Tile+tl.arange(0,Tile)
    offset=tl.load(Cu+row)
    lim=tl.load(Cu+row+1)-offset
    if page*Tile>=lim:
        return
    req=tl.load(Req+row).to(tl.int64)
    length=tl.load(Lens+row)
    pos=tl.load(Ids+row*T+i,mask=i<T,other=-1)
    ok=(i<lim)&(pos>=0)&(pos<length)
    slot=tl.load(Table+req*R+pos,mask=ok,other=0).to(tl.int64)
    base=(slot//64*H+head)*16384
    d=ch*D+tl.arange(0,D)
    k=tl.load(K+(base+slot%64*256)[:,None]+d[None,:],mask=ok[:,None],other=0.)
    v=tl.load(V+(base+slot%64)[:,None]+64*d[None,:],mask=ok[:,None],other=0.)
    dst=((offset+i)*H+head)[:,None]*256+d[None,:]
    tl.store(A+dst,k.to(tl.float32)*Ks,mask=ok[:,None])
    tl.store(B+dst,v.to(tl.float32)*Vs,mask=ok[:,None])
def pack(k,v,table,req,ids,lens,cu,a,b,m,T,page_size,ks,vs,D=256,Tile=8,W=4):
    assert k.is_contiguous() and v.is_contiguous() and ids.is_contiguous() and table.stride(1)==1
    assert k.shape[1:]==(2,64,256) and v.shape[1:]==(2,256,64)
    assert a.is_contiguous() and b.is_contiguous()
    _packed[(triton.cdiv(T,Tile),m,2*(256//D))](k,v,table,req.contiguous(),ids,lens.contiguous(),cu,a,b,ks,vs,table.stride(0),T,2,D,Tile,num_warps=W,num_stages=1)
    key=(m,T,D,Tile,W,torch.cuda.is_current_stream_capturing())
    if key not in _seen:
        print('RSI exact pack',key,flush=True)
        _seen.add(key)
