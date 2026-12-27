"""Render from the released projections, audit PNGs, or train all five scenes."""
from ensemble4 import cache, result, ROOT, SCENES, init, read, sha, uint, rgb_scores, AlexLPIPS, Image, torch, np
from pathlib import Path
import argparse,subprocess,sys,csv,shutil
BASE=ROOT.parent
def run(*args):
    subprocess.run([sys.executable,'-B',str(BASE/'code'/args[0]),*args[1:]],check=True)
def train():
    assert not (ROOT/'fusion/disk4/config.json').exists(), 'Use a fresh training workspace without frozen weights'
    for s in SCENES:
        data=ROOT/'inner_data'/s
        (data/'images').mkdir(parents=True,exist_ok=True)
        for n in read(data/'split.json')['train']:
            shutil.copyfile(ROOT/'data'/s/'images'/n,data/'images'/n)
        for fold in ['inner','full']:run('disk4.py',s,fold)
        for v in 'bc':run('replica4.py',s,'full',v)
    run('decoder4.py','disk4','20000')
    for mode in ('validation','freeze'):run('eval4.py',mode,'disk4','--steps','10000','20000')
    run('ensemble4.py')
def render(s):
    rule=read(ROOT/'ensemble4'/s/'selection.json')
    active=[(v,w) for v,w in zip('abc',rule['weights']) if w]
    for v,w in active:cache(s,'' if v=='a' else v,'test')
    out=ROOT/'diskensemble'/s/'renders'
    out.mkdir(exist_ok=True,parents=True)
    for n in read(ROOT/'data'/s/'split.json')['test']:
        x=[torch.from_numpy(np.load(ROOT/'ensemble4'/s/'test'/v/(n+'.npy'))).float().cuda() for v,w in active]
        im=uint(result(x,[w for v,w in active],rule['detail']))
        Image.fromarray(im).save(out/n)
def audit(s,net,video):
    d=ROOT/'data'/s
    out=ROOT/'diskensemble'/s/'renders'
    names=read(d/'split.json')['test']
    assert sorted(p.name for p in out.glob('*.png'))==names
    with (BASE/'scores'/s/'scores.csv').open() as f:record=list(csv.DictReader(f))
    assert names==[r['view'] for r in record]
    vals=[];matches=0
    for n,r in zip(names,record):
        ref=d/'images'/n
        assert sha(ref)==r['ref_sha256'],n
        matches+=int(sha(out/n)==r['render_sha256'])
        vals.append(dict(view=n,**rgb_scores(np.array(Image.open(out/n)),np.array(Image.open(ref)),'cuda',net)))
    with (out.parent/'recomputed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=vals[0]);writer.writeheader();writer.writerows(vals)
    print(s,'matching PNG hashes',matches,'/',len(names))
    for k in ['psnr','ssim','lpips']:
        m=np.mean([v[k] for v in vals])
        print(k,m,'delta',m-np.mean([float(v[k]) for v in record]))
    if video:
        subprocess.run(['ffmpeg','-v','error','-y','-f','image2pipe','-framerate',str(max(2,round(len(names)/9))),'-vcodec','png','-i','pipe:0','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2,setsar=1','-pix_fmt','yuv420p','-c:v','libx264','-threads','3','-crf','12','-movflags','+faststart',str(out.parent/(s+'.mp4'))],input=b''.join((out/n).read_bytes() for n in names),check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['render','score','train','project'])
    p.add_argument('--scene',choices=SCENES)
    p.add_argument('--video',action='store_true')
    a=p.parse_args()
    init()
    if a.mode=='train':
        assert not a.scene
        train()
    with torch.inference_mode():
        net=AlexLPIPS().eval().cuda()
        for s in ([a.scene] if a.scene else SCENES):
            if a.mode=='project':
                for v,w in zip('abc',read(ROOT/'ensemble4'/s/'selection.json')['weights']):
                    if not w:continue
                    if v=='a':run('disk4.py',s,'full')
                    else:run('replica4.py',s,'full',v)
            if a.mode in ['render','project']:render(s)
            audit(s,net,a.video)
