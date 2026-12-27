"""Choose a scene-level disk ensemble and high-frequency gain on validation only."""
from eval4 import *
import decoder4
import itertools
folder=ROOT/'fusion/disk4'
def path4(v):
 def make(s,k):
    d=ROOT/('disk4'+v)/s/'full'
    return d,d/(k+'.json')
 return make
@torch.inference_mode()
def cache(s,v,kind):
 decoder4.paths=path4(v)
 out=ROOT/'ensemble4'/s/kind/(v or 'a')
 if (out/'done.json').exists():return
 out.mkdir(exist_ok=True,parents=True)
 rule=read(folder/'selection.json')[s]
 net=load_net(folder,rule['step'])
 bank=ViewBank(s,kind)
 for i,n in enumerate(bank.names):
    pred,base,ref=predict(net,bank,i)
    assert (ref is None)==(kind=='test')
    arr=base+rule['weight']*(pred-base)
    assert torch.isfinite(arr).all()
    np.save(out/(n+'.npy'),arr.half().cpu().numpy())
 save(out/'done.json',dict(rule=rule,split=sha(ROOT/'data'/s/'split.json')))
 print(s,v,kind,len(bank),flush=True)
def imgs(s,kind,n):
 return torch.stack([torch.from_numpy(np.load(ROOT/'ensemble4'/s/kind/v/(n+'.npy'))).float().cuda() for v in 'abc'])
def result(x,weights,detail):
 return sharpen(sum(u*w for u,w in zip(x,weights))/sum(weights),detail)
@torch.inference_mode()
def select(s,net):
 cfg=ROOT/'ensemble4'/s/'selection.json'
 d=ROOT/'data'/s
 if not cfg.exists():
    options=list(itertools.product([(1,0,0),(0,1,0),(0,0,1),(1,1,1),(2,1,1),(1,2,1),(1,1,2),(1,1,0),(1,0,1),(0,1,1)],[0.,.08,.18,.30]))
    vals=[]
    for n in read(d/'split.json')['validation']:
        x=imgs(s,'validation',n)
        gt=decoder4.get_target(s,'validation',n)
        vals.append([list(rgb_scores(uint(result(x,w,z)),gt,'cuda',net).values()) for w,z in options])
    av=np.mean(vals,axis=0)
    regret=av*np.array([1.,20.,-25.])
    regret=regret.max(0)-regret
    idx=int(np.argmin(regret.sum(1)+regret.max(1)))
    w,z=options[idx]
    save(cfg,dict(weights=w,detail=z,metrics=av[idx].tolist(),options=options,validation=av.tolist(),n=len(vals)))
 rule=read(cfg)
 print(s,rule['weights'],rule['detail'],rule['metrics'],flush=True)
@torch.inference_mode()
def finish(s):
 d=ROOT/'data'/s
 rule=read(ROOT/'ensemble4'/s/'selection.json')
 out=ROOT/'diskensemble'/s
 (out/'renders').mkdir(exist_ok=True,parents=True)
 for n in read(d/'split.json')['test']:
    x=imgs(s,'test',n)
    Image.fromarray(uint(result(x,rule['weights'],rule['detail']))).save(out/'renders'/n)
 save(out/'finished.json',dict(complete=True,split_sha256=sha(d/'split.json'),weights=rule['weights'],detail=rule['detail']))
if __name__=='__main__':
 init()
 scorer=AlexLPIPS().cuda().eval()
 for v in ('','b','c'):
    for s in ['flowers','bicycle','train','grass','sculpture']:
        while not (path4(v)(s,'validation')[0]/'done.json').exists():time.sleep(10)
        cache(s,v,'validation')
        if v=='c':select(s,scorer)
 for s in SCENES:
    for v in ('','b','c'):cache(s,v,'test')
    finish(s)
