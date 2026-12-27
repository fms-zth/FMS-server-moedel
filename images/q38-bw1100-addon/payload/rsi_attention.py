import torch,triton
import triton.language as tl
_seen=set()
@triton.jit
def _attn(Q,K,V,CU,Cnt,O,Scale,BN:tl.constexpr):
    idx=tl.program_id(0)
    row=idx//2
    h=idx%2
    offset=tl.load(CU+row)
    n=tl.load(Cnt+row)
    a=tl.arange(0,16)
    d=tl.arange(0,256)
    ptr=(idx*12+a[:,None])*256+d[None,:]
    q=tl.load(Q+ptr,mask=a[:,None]<12,other=0.)
    q=(q*Scale*1.4426950408).to(tl.bfloat16)
    mx=tl.full((16,),-float('inf'),tl.float32)
    den=tl.zeros((16,),tl.float32)
    acc=tl.zeros((16,256),tl.float32)
    for u in range(0,n,BN):
        c=u+tl.arange(0,BN)
        p=((offset+c)*2+h)*256
        k=tl.load(K+p[None,:]+d[:,None],mask=c[None,:]<n,other=0.)
        v=tl.load(V+p[:,None]+d[None,:],mask=c[:,None]<n,other=0.)
        dot=tl.dot(q,k)
        dot=tl.where(c[None,:]<n,dot,-float('inf'))
        nxt=tl.maximum(mx,tl.max(dot,1))
        alpha=tl.math.exp2(mx-nxt)
        probs=tl.math.exp2(dot-nxt[:,None])
        acc=tl.dot(probs.to(tl.bfloat16),v,acc*alpha[:,None])
        den=den*alpha+tl.sum(probs,1)
        mx=nxt
    tl.store(O+ptr,acc/tl.where(den[:,None]>0.,den[:,None],1.),mask=a[:,None]<12)
def attention(q,k,v,cu,cnt,scale,BN=32,W=8,S=2):
    out=torch.empty_like(q,memory_format=torch.contiguous_format)
    _attn[(q.shape[0]*2,)](q.contiguous(),k,v,cu,cnt,out,scale,BN,num_warps=W,num_stages=S)
    key=q.shape[0],BN,W,S,torch.cuda.is_current_stream_capturing()
    if key not in _seen:
        print('RSI packed attention',key,flush=True)
        _seen.add(key)
    return out
