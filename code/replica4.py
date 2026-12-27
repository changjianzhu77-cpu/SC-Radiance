"""Fit compact polynomial disks with the modified surfel backend. No Gaussian checkpoint."""
from jr_guide import *
import random,sys
here=ROOT.parent
sys.path[:0]=[str(here/'gh'),str(here/'patch/disk')]
import jr_run as gh
assert (here/'patch/disk') in Path(gh.original_module.__file__).parents
from scene import GaussianModel as Disks
from utils.loss_utils import ssim
from utils.camera_utils import cameraList_from_camInfos
from PIL import Image
torch.set_num_threads(3)
def run(s,fold):
 variant=sys.argv[3];seed=128 if variant=='b' else 213;torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
 d=ROOT/('inner_data' if fold=='inner' else 'data')/s
 data=ROOT/'data'/s
 out=ROOT/('disk4'+variant)/s/fold
 if (out/'done.json').exists():return
 out.mkdir(parents=True,exist_ok=True)
 split=read(d/'split.json');src=split['train']
 assert set(src)<=set(read(data/'split.json')['train'])
 steps=12000
 args,opt,pipe=gh.configuration(d,out,steps,False)
 opt.position_lr_max_steps=steps
 cloud,extent,cams,_=gh.load_scene(d,args,split)
 model=Disks(1 if variant=='b' else 2);model.create_from_pcd(cloud,extent);model.training_setup(opt)
 bg=torch.zeros(3,device='cuda')
 stack=[];start=time.time();i=0
 ck=out/'disk.pt'
 field=here/(s+'-'+(sys.argv[3] if 'variant' in locals() else 'a')+'-field.npz')
 if fold=='full' and field.exists():
    with np.load(field,allow_pickle=False) as a:
        model.active_sh_degree=int(a['degree'])
        for name in ('xyz','features_dc','features_rest','scaling','rotation','opacity'):
            setattr(model,'_'+name,torch.nn.Parameter(torch.tensor(a[name],device='cuda')))
    i=steps
 elif ck.exists():
    state,i,rng,gpu,stack=torch.load(ck,weights_only=False)
    model.restore(state,opt);random.setstate(rng);torch.cuda.set_rng_state(gpu)
 for j in range(i+1,steps+1):
    model.update_learning_rate(j)
    if j%1000==0:model.oneupSHdegree()
    if not stack:stack=random.sample(range(len(cams)),len(cams))
    cam=cams[stack.pop()]
    r=gh.render(cam,model,pipe,bg)
    a,b=r['render'],cam.original_image.cuda()
    loss=.8*(a-b).abs().mean()+.2*(1-ssim(a,b))
    if j>3500:loss=loss+(20 if variant=='b' else 1)*r['rend_dist'].mean()
    if j>8500:loss=loss+.012*(1-(r['rend_normal']*r['surf_normal']).sum(0)).mean()
    loss.backward()
    with torch.no_grad():
        if j<8800:
            v=r['visibility_filter']
            model.max_radii2D[v]=torch.maximum(model.max_radii2D[v],r['radii'][v])
            model.add_densification_stats(r['viewspace_points'],v)
            if j>500 and j%150==0:
                model.densify_and_prune((.00032 if variant=='b' else .00019) if len(model.get_xyz)<900000 else .002,.045,extent,30 if j>3000 else None)
            if j in (3000,6000):model.reset_opacity()
        model.optimizer.step();model.optimizer.zero_grad(set_to_none=True)
        if j%500==0 or j==1:print(s,fold,j,len(model.get_xyz),float(loss),round(time.time()-start,1),flush=True)
        if j%4000==0:
            assert torch.isfinite(loss)
            torch.save((model.capture(),j,random.getstate(),torch.cuda.get_rng_state(),stack),out/'tmp.pt')
            (out/'tmp.pt').replace(ck)
 info=read(data/'protocol.json')
 w,h,fx,fy,cx,cy=info['K']
 K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
 o=np.stack([info['poses'][n][0] for n in src]);R=np.stack([info['poses'][n][1] for n in src])
 @torch.no_grad()
 def frame(n):
    p=out/(n+'.npy')
    if p.exists():return np.load(p)
    c,rot=map(np.array,info['poses'][n])
    cam=gh.CameraInfo(0,rot.T,-rot@c,gh.focal2fov(fy,h),gh.focal2fov(fx,w),Image.new("RGB",(w,h)),n,n,w,h)
    cam=cameraList_from_camInfos([cam],1.,args)[0]
    pipe.depth_ratio=0.;r=gh.render(cam,model,pipe,bg)
    pipe.depth_ratio=1.;r2=gh.render(cam,model,pipe,bg)
    z,med=r['surf_depth'],r2['surf_depth']
    inv=torch.where(z>.01,1/z,0)
    mid=torch.where(med>.01,1/med,inv)
    a=torch.cat([r['render'].clamp(0,1),mid,inv,(mid-inv).abs(),r['rend_alpha']]).permute(1,2,0).half().cpu().numpy()
    assert np.isfinite(a).all()
    np.save(p,a);return a
 for kind in (['inner'] if fold=='inner' else ['validation','test']):
    rows={}
    for n in (split['test'] if fold=='inner' else split[kind]):
        c,rot=map(np.array,info['poses'][n]);z=frame(n)[::5,::5,3].astype(float)
        depth=float(1/np.median(z[z>0]))
        dist=np.linalg.norm(o-c,axis=1)/depth;ang=np.linalg.norm(R[:,2]-rot[2],axis=1)
        score=dist+.43*ang+.16*np.linalg.norm(R[:,0]-rot[0],axis=1)
        neighbors=[]
        for k in score.argsort()[:6]:
            frame(src[k])
            neighbors.append(dict(src=src[k],A=(K@R[k]@rot.T@np.linalg.inv(K)).tolist(),b=(K@R[k]@(c-o[k])).tolist(),angle=float(ang[k]),base=float(dist[k])))
        rows[n]=dict(median=depth,neighbors=neighbors)
    (out/(kind+'.json')).write_text(json.dumps(dict(kind=kind,rows=rows,split_sha256=sha(data/'split.json'))))
 (out/'done.json').write_text(json.dumps(dict(steps=steps,count=len(model.get_xyz),split=sha(d/'split.json'),seconds=time.time()-start)))
if __name__=='__main__':run(*sys.argv[1:3])


