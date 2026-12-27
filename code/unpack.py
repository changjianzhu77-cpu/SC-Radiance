"""Extract only the bundles requested for a given mode into a clean clone."""
from pathlib import Path
import argparse, json,zipfile,shutil,hashlib
p=argparse.ArgumentParser()
p.add_argument('mode',choices=['score','render','project','train'])
p.add_argument('assets',type=Path)
p.add_argument('--scene',choices=['bicycle','flowers','train','grass','sculpture'])
a=p.parse_args()
r=Path(__file__).resolve().parents[1]
checks={l[66:]:l[:64] for l in (r/'SHA256SUMS').read_text().splitlines()}
def unpack(name):
    src=a.assets/name
    if not src.exists():src=a.assets/('review-data' if name.endswith('-inputs.zip') else 'release')/name
    h=hashlib.sha256()
    with src.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    if h.hexdigest()!=checks[name]:raise ValueError(name)
    if name.endswith('.zip'):
        with zipfile.ZipFile(src) as z:z.extractall(r)
    else:shutil.copyfile(src,r/name)
    print('Verified',name)
if a.mode=='train':
    assert not a.scene
    assert not list(r.glob('*-field.npz')) and not list((r/'jr').glob('disk*'))
    for d in ['fusion','ensemble4']:
        (r/'jr'/d).rename(r/'jr'/('published_'+d))
for s in ([a.scene] if a.scene else ['bicycle','flowers','train','grass','sculpture']):
    unpack(s+'-inputs.zip')
    if a.mode=='score':unpack(s+'-png.zip')
    if a.mode in ('render','project'):
        w=json.loads((r/'jr/ensemble4'/s/'selection.json').read_text())['weights']
        for v,t in zip('abc',w):
            if t:unpack(s+'-'+v+('-cache.zip' if a.mode=='render' else '-field.npz'))
