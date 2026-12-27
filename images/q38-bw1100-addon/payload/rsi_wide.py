import torch
import triton
import triton.language as tl
_seen=set()

@triton.jit
def _project(X,W,Y,Routes,Experts,Count,Weights,Tokens,
             K:tl.constexpr,N:tl.constexpr,M:tl.constexpr,
             BN:tl.constexpr,BK:tl.constexpr,G:tl.constexpr):
    # Row order in the two intermediate buffers is padded expert order.
    # Remote expert blocks never touch memory. Only the down epilogue scatters.
    pid=tl.program_id(0)
    limit=tl.load(Count)
    nblocks=N//BN
    ntiles=limit//M
    if pid >= ntiles*nblocks:
        return
    g=pid//(G*nblocks)
    span=tl.minimum(G,ntiles-g*G)
    tile=g*G+(pid%(G*nblocks))%span
    col=(pid%(G*nblocks))//span
    expert=tl.load(Experts+tile)
    if expert<0:
        return
    j=tile*M+tl.arange(0,M)
    orig=tl.load(Routes+j)
    ok=(orig>=0)&(orig<Tokens)
    row=j
    c=col*BN+tl.arange(0,BN)
    a=tl.arange(0,BK)
    xp=X+row[:,None]*K+a[None,:]
    wp=W+expert*N*K+c[None,:]*K+a[:,None]
    acc=tl.zeros((M,BN),tl.float32)
    for i in range(0,K//BK):
        xx=tl.load(xp,mask=ok[:,None],other=0.)
        ww=tl.load(wp)
        acc+=tl.dot(xx,ww)
        xp+=BK
        wp+=BK
    dest=orig
    wwgt=tl.load(Weights+orig,mask=ok,other=0.)
    acc*=wwgt[:,None]
    tl.store(Y+dest[:,None]*N+c[None,:],acc,mask=ok[:,None])

@triton.jit
def _sum(X,IDs,Y,Scale:tl.constexpr,D:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*D+tl.arange(0,D)
    acc=tl.zeros((D,),tl.float32)
    for i in tl.static_range(10):
        expert=tl.load(IDs+row*10+i)
        if expert>=0:
            acc+=tl.load(X+(row*10+i)*2560+col,mask=col<2560,other=0.).to(tl.float32)
    tl.store(Y+row*2560+col,acc*Scale,mask=col<2560)

@triton.jit
def _gate(X,W,Y,Routes,Experts,Count,Tokens,M:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,G:tl.constexpr):
    pid=tl.program_id(0)
    nt=tl.load(Count)//M
    nc=640//BN
    if pid>=nt*nc:
        return
    g=pid//(G*nc)
    span=tl.minimum(G,nt-g*G)
    tile=g*G+pid%(G*nc)%span
    e=tl.load(Experts+tile)
    if e<0:
        return
    j=tile*M+tl.arange(0,M)
    orig=tl.load(Routes+j)
    ok=(orig>=0)&(orig<Tokens)
    c=pid%(G*nc)//span*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    xp=X+(orig//10)[:,None]*2560+k[None,:]
    wp=W+e*1280*2560+c[None,:]*2560+k[:,None]
    ga=tl.zeros((M,BN),tl.float32)
    up=tl.zeros((M,BN),tl.float32)
    for i in range(0,2560//BK):
        x=tl.load(xp,mask=ok[:,None],other=0.)
        a=tl.load(wp)
        b=tl.load(wp+640*2560)
        ga+=tl.dot(x,a)
        up+=tl.dot(x,b)
        xp+=BK
        wp+=BK
    u=ga.to(tl.bfloat16).to(tl.float32)
    v=up.to(tl.bfloat16).to(tl.float32)
    act=(u/(1.+tl.exp(-u))).to(tl.bfloat16)
    tl.store(Y+j[:,None]*640+c[None,:],act.to(tl.float32)*v,mask=ok[:,None])
def compact(x,w1,w2,weights,ids,order,experts,count,out,m,scale,up,down):
    n=x.size(0)
    cap=order.numel();tiles=cap//m
    b=x.new_empty((cap,640));y=x.new_empty((n*10,2560))
    bn,bk,warps,stages,group=up
    dn,dk,dw,ds,dg=down
    assert 640%bn==0 and 2560%bk==0
    _gate[(tiles*(640//bn),)](x,w1,b,order,experts,count,n*10,m,bn,bk,group,num_warps=warps,num_stages=stages)
    _project[(tiles*(2560//dn),)](b,w2,y,order,experts,count,weights,n*10,640,2560,m,dn,dk,dg,num_warps=dw,num_stages=ds)
    _sum[(n,5)](y,ids,out,scale,512,num_warps=4)
    key=(m,n,up,down,torch.cuda.is_current_stream_capturing())
    if key not in _seen and len(_seen)<50:
        print("RSI short M16" if m==16 else "RSI wide local",key,flush=True)
        _seen.add(key)
    return out
