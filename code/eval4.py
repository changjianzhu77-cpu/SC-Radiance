"""Selection uses the validation poses for each scene. Evaluation runs only after freezing."""
import csv,sys,os,time,json,argparse
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from decoder4 import DiskChain,ViewBank,init,predict,save
from jr_guide import ROOT,SCENES,read,sha
from decoder4 import paths
from metrics import AlexLPIPS,rgb_scores

def uint(img):return img.clamp(0,1).mul(255).round().byte().cpu().numpy()
def sharpen(x,amount):
    if amount==0:return x
    v=x.permute(2,0,1)[None]
    low=F.avg_pool2d(v,3,1,1,count_include_pad=False)
    return x+amount*(v-low)[0].permute(1,2,0)
def load_net(folder,step):
    ckpt=folder/f'model_{step}.pt'
    d=torch.load(ckpt,map_location='cpu',weights_only=True)
    assert step==d['step'] and d['config']==read(folder/'config.json')
    net=DiskChain()
    net.load_state_dict(d['model'])
    return net.eval().cuda().to(memory_format=torch.channels_last)

def val(scene,tag,steps,scorer,context=True):
    folder=ROOT/'fusion'/tag
    kind='validation'
    outs=folder/('validation' if context else 'no_context')/scene
    outs.mkdir(exist_ok=True,parents=True)
    bank=ViewBank(scene,kind)
    assert len(bank)==len(read(ROOT/"data"/scene/"split.json")["validation"])
    for step in steps:
        path=outs/f'{step}.json'
        if path.exists():continue
        net=load_net(folder,step)
        rows=[]
        start=time.time()
        for idx,name in enumerate(bank.names):
            pred,base,gt=predict(net,bank,idx,context)
            vals=[]
            combos=[(0.,0.),(1.,0.)]
            if True:
                combos+=[(w,s) for w in [.85,1.,1.1] for s in [.08,.16]]
            for weight,detail in combos:
                x=sharpen(base+weight*(pred-base),detail)
                img=uint(x)
                if detail==0 and weight==1:Image.fromarray(img).save(outs/f'{step}_{name}')
                vals.append(dict(view=name,step=step,weight=weight,detail=detail,**rgb_scores(img,uint(gt),'cuda',scorer)))
            rows.append(vals)
        mean=[]
        for i,r in enumerate(rows[0]):
            avg={k:float(np.mean([v[i][k] for v in rows])) for k in ['psnr','ssim','lpips']}
            mean.append(dict(step=step,weight=r['weight'],detail=r['detail'],**avg))
        for r in mean:
            gains=np.array([r['psnr']-mean[0]['psnr'],15*(r['ssim']-mean[0]['ssim']),15*(mean[0]['lpips']-r['lpips'])])
            r['score']=float(gains.sum()+2*min(gains))
        save(path,dict(mean=mean,rows=rows,seconds=time.time()-start,checkpoint=sha(folder/f'model_{step}.pt'),
                       val_sha256=sha(paths(scene,kind)[1]),context=context))
        print(scene,'proxy, raw, best',mean[0],mean[1],max(mean[1:],key=lambda m:m['score']),flush=True)
def freeze(tag,steps):
    folder=ROOT/'fusion'/tag
    assert read(folder/'finished.json')['steps']==max(steps)
    rules={}
    for scene in SCENES:
        records=[]
        for step in steps:
            doc=read(folder/'validation'/scene/f'{step}.json')
            assert doc['context'] and doc['checkpoint']==sha(folder/f'model_{step}.pt')
            assert doc['val_sha256']==sha(paths(scene,'validation')[1])
            assert [row[0]['view'] for row in doc['rows']]==read(ROOT/'data'/scene/'split.json')['validation']
            records.extend([m for m in doc['mean'] if m['weight']>0])
        best=max(records,key=lambda r:r['score'])
        rules[scene]=dict(**best,checkpoint=sha(folder/f"model_{best['step']}.pt"))
        print(scene,best,flush=True)
    p=folder/'selection.json'
    if p.exists():assert read(p)==rules
    else:save(p,rules)

def test(scene,tag):
    folder=ROOT/'fusion'/tag
    rule=read(folder/'selection.json')[scene]
    assert rule['checkpoint']==sha(folder/f"model_{rule['step']}.pt")
    out=ROOT/'diskjoint'/scene
    if (out/'finished.json').exists():return
    net=load_net(folder,rule['step'])
    bank=ViewBank(scene,'test')
    assert len(bank)==len(read(ROOT/"data"/scene/"split.json")["test"])
    (out/'renders').mkdir(exist_ok=True,parents=True)
    meta=dict(scene=scene,method='diskjoint',selection=rule,weights=tag,seed=42,guide='compact polynomial disks',
              split_sha256=sha(ROOT/'data'/scene/'split.json'),checkpoint_sha256=rule['checkpoint'],
              selection_sha256=sha(folder/'selection.json'),code_sha256=sha(ROOT.parent/'code/decoder4.py'),
              geometry=sha(paths(scene,'test')[0]/'disk.pt'))
    if (out/'config.json').exists(): assert meta==read(out/'config.json')
    save(out/'config.json',meta)
    t=time.time()
    for i,name in enumerate(bank.names):
        pred,base,gt=predict(net,bank,i)
        assert gt is None
        img=sharpen(base+rule['weight']*(pred-base),rule['detail'])
        if not torch.isfinite(img).all():raise ValueError(name)
        Image.fromarray(uint(img)).save(out/'renders'/name,compress_level=1)
        if i%10==9:print(scene,i+1,len(bank),round(time.time()-t,1),flush=True)
    save(out/'finished.json',dict(split_sha256=meta['split_sha256'],steps=rule['step'],complete=True,count=len(bank),seconds=time.time()-t))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['validation','freeze','test','no-context'])
    ap.add_argument('tag')
    ap.add_argument('--steps',type=int,nargs='+',default=[])
    ap.add_argument('--scenes',nargs='+',default=list(SCENES))
    args=ap.parse_args()
    init()
    torch.backends.cudnn.allow_tf32=False
    with torch.no_grad():
        if args.mode=='freeze':freeze(args.tag,args.steps)
        elif args.mode=='test':
            for scene in args.scenes:test(scene,args.tag)
        else:
            scorer=AlexLPIPS().eval().cuda()
            for scene in args.scenes:
                steps=args.steps or [read(ROOT/'fusion'/args.tag/'selection.json')[scene]['step']]
                val(scene,args.tag,steps,scorer,args.mode=='validation')

