"""Independent compact disk field and learned joint reduction."""
from pathlib import Path
import json,math,sys,random,time
from functools import lru_cache
import numpy as np
from PIL import Image
import torch
import shutil
from torch import nn
from torch.nn import functional as F
from jr_guide import ROOT,SCENES,paths,read,sha,config

def paths(scene,kind):
    cache=ROOT/'disk4'/scene/('inner' if kind=='inner' else 'full')
    return cache,cache/(kind+'.json')
def rgb(p):
    with Image.open(p) as im: return np.array(im.convert('RGB'),dtype=np.uint8)
def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))
def get_target(scene,kind,name):
    assert kind in ['inner','validation']
    data=ROOT/'data'/scene
    split=read(data/'split.json')
    assert name in split['train' if kind=='inner' else 'validation']
    return rgb(data/('images' if kind=='inner' else 'validation')/name)

class ViewBank:
    def __init__(self,scene,kind='inner',device='cpu'):
        data,run,sources,queries=config(scene,kind)
        cache,index=paths(scene,kind)
        meta=read(index)
        assert meta['split_sha256']==sha(data/'split.json') and meta['kind']==kind
        assert list(meta['rows'])==queries
        self.scene=scene
        self.kind=kind
        self.names=queries
        self.w,self.h,fx,fy,cx,cy=read(data/'protocol.json')['K']
        self.items=[]
        entries={}
        for name,row in meta['rows'].items():
            v=row['neighbors']
            assert len(v)==6 and all(x['src'] in sources and x['src']!=name for x in v)
            for x in v:
                s=x['src']
                if s not in entries:
                    features=np.load(cache/(s+'.npy'))
                    ref=rgb(data/'images'/s).astype(np.float32)/255.
                    # Source RGB, disk RGB and inverse depth for visibility checking.
                    a=np.concatenate((ref,features[...,:4],features[...,6:7]),axis=-1)
                    entries[s]=torch.from_numpy(a.astype(np.float16)).to(device)
            ref=get_target(scene,kind,name) if kind!='test' else None
            guide=torch.from_numpy(np.load(cache/(name+'.npy'))).to(device)
            if ref is not None:ref=torch.from_numpy(ref).to(device)
            A=torch.tensor([x['A'] for x in v],device=device,dtype=torch.float32)
            b=torch.tensor([x['b'] for x in v],device=device,dtype=torch.float32)
            cam=torch.tensor([[x['base'],x['angle']] for x in v],device=device)
            self.items.append((guide,[entries[x['src']] for x in v],ref,A,b,cam,row['median']))
        self.bytes=sum(v.numel()*v.element_size() for v in entries.values())+sum(x[0].numel()*2 for x in self.items)
    def __len__(self):return len(self.items)
    def inputs(self,i):
        guide,views,ref,A,b,cam,med=self.items[i]
        return (guide.cuda().float(),torch.stack(views).cuda().float().permute(0,3,1,2),
           None if ref is None else ref.cuda().float()/255,A.cuda(),b.cuda(),cam.cuda(),med)

def project(data,xy):
    g,ref,gt,A,b,cam,dmed=data
    # xy: [B,H,W,2] integer indices. Pixel centers are at half-integers.
    vnum,_,h,w=ref.shape
    x,y=xy.unbind(-1)
    p=g[y,x]
    shape=xy.shape[:-1]
    px=F.pad(xy.float()+.5,(0,1),value=1.)
    Hp=F.linear(px,A.flatten(0,1)).view(*shape,vnum,3)
    inv,avg,dev,alpha=p[...,3:].unbind(-1)
    mid=torch.where(inv>.001,inv,torch.where(avg>.001,avg,1/dmed)).clamp(.004,10.)
    # Scale each search interval by the parallax induced in the nearest source views.
    proj=Hp+mid[...,None,None]*b
    normz=proj[...,2:].clamp_min(.15)
    uv=proj[...,:2]/normz
    jac=(b[:,:2]-uv*b[:,2:])/normz
    rate=jac.norm(dim=-1).mean(-1).clamp_min(1.)
    gap=torch.minimum(rate.reciprocal(),.20*mid)
    signs=xy.new_tensor([6.,2.75,1.25,.55,0.,-.55,-1.25,-2.75,-6.],dtype=torch.float32)
    zinv=(mid[...,None]+gap[...,None]*signs).clamp_min(mid[...,None]*.12)
    zz=Hp.unsqueeze(-3)+zinv[...,None,None]*b
    z=zz[...,2:].clamp_min(.02)
    uv=zz[...,:2]/z
    grid=uv*xy.new_tensor([2./w,2./h],dtype=torch.float32)-1.
    ok=((grid.abs()<1).all(-1)&(zz[...,2]>.02)).unsqueeze(-1).float()
    samp=F.grid_sample(ref,grid.movedim(-2,0).reshape(vnum,-1,9,2),
          mode='bilinear',padding_mode='border',align_corners=False)
    samp=samp.permute(2,3,0,1).reshape(*shape,9,vnum,8)
    base=p[...,:3]
    c=base[...,None,None,:]
    src=samp[...,:3]
    proj_rgb=samp[...,3:6]
    dz=samp[...,6:7]*z/zinv[...,None,None]-1
    rel=(src-c)
    prior_err=proj_rgb-c
    gain=(src-proj_rgb)
    # Neighbor color agreement at the current depth.
    mean=(src*ok).sum(-2,keepdim=True)/ok.sum(-2,keepdim=True).clamp_min(1)
    geom=torch.cat((ok,dz.clamp(-1,1),torch.exp(-12*dz.abs()),samp[...,7:8],
                   (cam*4).clamp(max=2).expand(*src.shape[:-1],2)),dim=-1)
    features=torch.cat([rel*3,gain*5,prior_err.abs()*3,(src-mean).abs()*3,geom],dim=-1)
    color=(src-c)*ok
    q=(ok*torch.exp(-10*dz.abs())).mean(-2).squeeze(-1)
    delta=zinv.reciprocal()
    step=F.pad(delta.diff(dim=-1),(1,0))
    attrs=torch.stack([(zinv/mid[...,None]-1),((avg[...,None]-zinv)/gap[...,None]).clamp(-4,4)*.25,
                       (dev/mid).clamp(max=2)[...,None].expand_as(q),q,
                       alpha[...,None].expand_as(q),signs.expand_as(q)/6,
                       (gap/mid)[...,None].expand_as(q)*5],-1)
    return (features,color,ok,q,attrs,base,step),None if gt is None else gt[y,x]

class Block(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(n,n,3,padding=1),nn.SiLU(),nn.Conv2d(n,n,3,padding=1))
    def forward(self,x):return x+self.conv(x)

class DiskChain(nn.Module):
    def __init__(self):
        super().__init__()
        self.per_view=nn.Sequential(nn.Linear(18,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU())
        self.match=nn.Sequential(nn.Conv2d(16,16,3,padding=1,groups=16),nn.SiLU(),nn.Conv2d(16,16,1))
        self.reliability=nn.Linear(16,1)
        self.embed=nn.Linear(29,24)
        self.context=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1))
        self.decode=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,16))
        self.refine=nn.Sequential(nn.Conv2d(22,32,3,padding=1),nn.SiLU(),Block(32),Block(32),Block(32),nn.Conv2d(32,4,3,padding=1))
        self.gate=nn.Linear(16,8)
        self.register_buffer('bias',torch.tensor([-3.,-2.,-1.,-.25,.7,.5,.2,-.1,-.4]))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
    def forward(self,inp,context=True):
        feat,rgb,ok,q,attrs,base,step=inp
        B,H,W,S,V,C=feat.shape
        hidden=self.per_view(feat)
        # Spatial agreement at the same depth rank per source suppresses isolated matches.
        patches=hidden.permute(0,3,4,5,1,2).reshape(B*S*V,16,H,W).contiguous(memory_format=torch.channels_last)
        hidden=hidden+self.match(patches).view(B,S,V,16,H,W).permute(0,4,5,1,2,3)
        logits=self.reliability(hidden).float().masked_fill(ok==0,-1e4)
        w=logits.softmax(-2)*ok
        pool=(hidden*w).sum(-2)
        source=(rgb*w).sum(-2)
        c=base[...,None,:].expand(-1,-1,-1,S,-1)
        local=self.embed(torch.cat((pool,3*source,attrs,c),-1))
        layers=local.permute(0,3,4,1,2).reshape(B*S,24,H,W)
        contextual=self.context(layers).view(B,S,24,H,W).permute(0,3,4,1,2)
        # Nine ordered depth proposals. Each defines a bounded state write
        # and a linear readout of the nearer state. Pad the tree to 16.
        dec=self.decode(torch.cat((local,contextual),-1)).float()
        coef=self.gate(dec).float()
        alpha=torch.sigmoid(dec[...,0:1]+self.bias[:,None])
        gate=coef[...,0:1].sigmoid()
        mix=.5*coef[...,1:2].sigmoid() if context else torch.zeros_like(gate)
        rgb=(c+source*torch.sigmoid(dec[...,1:2])+.06*dec[...,2:5].tanh()).clamp(0,1)
        candidate=(c+source+.1*coef[...,2:5].tanh()).clamp(0,1)
        def lin(z):return torch.where(z<.04045,z/12.92,((z+.055)/1.055)**2.4)
        A=1-alpha*(1-gate)
        B=(1-A)*lin(candidate)
        T=1-alpha
        M=alpha*mix
        Q=alpha*(1-mix)*lin(rgb)
        A,B,T,M,Q=[F.pad(z,(0,0,0,7),value=k) for z,k in zip((A,B,T,M,Q),(1.,0.,1.,0.,0.))]
        for _ in range(4):
            al,bl,tl,ml,ql=[z[...,::2,:] for z in (A,B,T,M,Q)]
            ar,br,tr,mr,qr=[z[...,1::2,:] for z in (A,B,T,M,Q)]
            A,B,T,M,Q=ar*al,ar*bl+br,tl*tr,ml+tl*mr*al,ql+tl*(mr*bl+qr)
        linear=((M+T)*lin(base[...,None,:])+Q).squeeze(-2)
        rough=torch.where(linear<.0031308,12.92*linear,1.055*linear.clamp_min(.00001).pow(1/2.4)-.055)-base
        weights=alpha*F.pad((1-alpha).cumprod(-2)[...,:-1,:],(0,0,1,0),value=1.)
        h=(weights*dec).sum(-2)
        im=torch.cat([h,rough*4.,base],-1).permute(0,3,1,2)
        corr=self.refine(im).float().permute(0,2,3,1)
        out=base+rough*(2*corr[...,3:].sigmoid())+.10*corr[...,:3].tanh()
        return out

def grid(x,y,w,h):
    u=x[:,None,None]+torch.arange(w,device='cuda')[None,None,:]
    v=y[:,None,None]+torch.arange(h,device='cuda')[None,:,None]
    return torch.stack(torch.broadcast_tensors(u,v),-1)

def crop_inputs(bank,idx,n=3,size=32):
    data=bank.inputs(idx)
    x=torch.randint(bank.w-size+1,(n,),device='cuda')
    y=torch.randint(bank.h-size+1,(n,),device='cuda')
    return project(data,grid(x,y,size,size))

@torch.no_grad()
def predict(net,bank,idx,context=True,strip=24):
    net.eval()
    data=bank.inputs(idx)
    width,height=bank.w,bank.h
    out=[]
    for start in range(0,height,strip):
        lo=max(start-13,0)
        hi=min(start+strip+13,height)
        xy=grid(torch.tensor([0],device='cuda'),torch.tensor([lo],device='cuda'),width,hi-lo)
        inp,_=project(data,xy)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=net(inp,context=context)
        out.append(result[0,start-lo:start-lo+min(strip,height-start)])
    return torch.cat(out),data[0][...,:3],data[2]

def lossfn(pred,gt):
    p,t=[v[:,4:-4,4:-4].permute(0,3,1,2) for v in (pred,gt)]
    d=p-t
    rgb=d.abs().mean()+1.5*d.square().mean()
    u,v,pp,tt,pt=F.avg_pool2d(torch.cat([p,t,p*p,t*t,p*t],dim=1),5,1).chunk(5,1)
    ssim=(2*u*v+1.e-4)*(2*(pt-u*v)+9.e-4)/((u*u+v*v+1.e-4)*(pp+tt-u*u-v*v+9.e-4))
    gradients=d.diff(dim=2).abs().mean()+d.diff(dim=3).abs().mean()
    return rgb+.13*(1-ssim.mean())+.12*gradients

class FeatureLoss(nn.Module):
    """Use a frozen VGG representation, independent of the AlexNet evaluation backbone."""
    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16,VGG16_Weights
        self.blocks=vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].requires_grad_(False).eval()
        self.register_buffer('mean',torch.tensor([.485,.456,.406]))
        self.register_buffer('std',torch.tensor([.229,.224,.225]))
    def forward(self,a,b):
        x=((torch.cat([a,b],0)-self.mean)/self.std).permute(0,3,1,2)
        loss=0.
        for i,layer in enumerate(self.blocks):
            x=layer(x)
            if i in (3,8,15):
                p,t=F.normalize(x.float(),dim=1,eps=1e-6).chunk(2)
                loss=loss+(p-t).square().sum(1).mean()
        return loss

def init():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    # Subpixel reprojections need FP32. BF16 is confined to the learned modules.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True

def fit(scens,tag,steps,perceptual=.045):
    init()
    out=ROOT/'fusion'/tag
    out.mkdir(exist_ok=True,parents=True)
    if (out/'finished.json').exists():
        assert read(out/'finished.json')['steps']==steps
        return
    banks=[ViewBank(s,'inner','cuda') for s in scens]
    net=DiskChain().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,fused=True,weight_decay=1e-4)
    vgg=FeatureLoss().eval().cuda().to(memory_format=torch.channels_last) if perceptual else None
    cfg=dict(code=sha(Path(__file__)),perceptual=perceptual,query_count={k:len(v) for k,v in zip(scens,banks)},seed=42,
             steps=steps,inner={s:sha(paths(s,'inner')[1]) for s in scens},params=sum(p.numel() for p in net.parameters()))
    if (out/'config.json').exists() and cfg!=read(out/'config.json'):
        raise ValueError('Checkpoint configuration changed. Use a different run tag.')
    shutil.copyfile(Path(__file__),out/'decoder.py')
    save(out/'config.json',cfg)
    print(cfg,flush=True)
    start=0
    resume=out/'resume.pt'
    elapsed=0.
    if resume.exists():
        d=torch.load(resume,map_location='cpu',weights_only=True)
        assert d['config']==cfg
        net.load_state_dict(d['model'])
        opt.load_state_dict(d['optimizer'])
        random.setstate(d['python'])
        torch.set_rng_state(d['cpu'])
        torch.cuda.set_rng_state(d['cuda'])
        start=d['step']
        elapsed=d['elapsed']
        print('Resuming step',start,flush=True)
    t=time.time()-elapsed
    avg=[]
    for i in range(start+1,steps+1):
        bank=random.choice(banks)
        inp,gt=crop_inputs(bank,random.randrange(len(bank)))
        net.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.0012*min(i/150,1)*(.05+.95*(math.cos(math.pi*i/steps)+1)/2)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=net(inp)
        loss=lossfn(pred,gt)
        if vgg is not None:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=loss+perceptual*vgg(pred,gt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        with torch.no_grad():
            avg.append(torch.stack([loss.detach(),(pred-gt).square().mean(),(inp[5]-gt).square().mean()]))
        if i in (1,10,50) or i%200==0 or i==steps:
            total,new,base=torch.stack(avg).mean(0).tolist()
            assert math.isfinite(total)
            print('step',i,'loss %.5f train PSNR %.2f vs %.2f, elapsed %.1fs, peak %.1f MB' %
                (total,-10*math.log10(new),-10*math.log10(base),time.time()-t,torch.cuda.max_memory_allocated()/2**20),flush=True)
            avg=[]
        if i in [steps//4,steps//2,steps]:
            torch.save(dict(model=net.state_dict(),step=i,config=cfg),out/'saved.tmp')
            (out/'saved.tmp').replace(out/f'model_{i}.pt')
        if i%200==0 or i==steps:
            torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),step=i,config=cfg,
                       cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                       python=random.getstate(),elapsed=time.time()-t),out/'resume.tmp')
            (out/'resume.tmp').replace(resume)
    save(out/'finished.json',dict(seconds=time.time()-t,steps=steps))

if __name__=='__main__':
    fit(sys.argv[3:] or SCENES,sys.argv[1],int(sys.argv[2]))

