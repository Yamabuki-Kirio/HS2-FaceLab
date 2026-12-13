from tools.client import request as r
from tools.cards import *
import time,hashlib,json
w=Path('workspace')
r('set',0,.94)
time.sleep(.8)
r('capture','trialSave',0,.5,0,19,9)
v=r('save','trialCard','trialSave')
r('load','base')
time.sleep(1)
assert r('read').split(',')[0]=='0.423'
r('load','trialCard')
time.sleep(1.5)
r('blink',0)
r('capture','trialB2',0,.5,0,19,9)
print('reloaded',r('read')==v)
_,a=read(w/'base.png')
n,b=read(w/'trialCard.png')
print('cover',(w/'trialCard.png').read_bytes()[:n]==(w/'trialSave.png').read_bytes())
print('changed', [k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)])
print('face', [k for k in face(a) if face(a)[k]!=face(b)[k]])
print('indices',[i for i,(x,y) in enumerate(zip(face(a)['shapeValueFace'],face(b)['shapeValueFace'])) if x!=y])
for row in json.loads((w/'base-hash.json').read_text(encoding='utf-8-sig')):
 assert hashlib.sha256(Path(row['Path']).read_bytes()).hexdigest().upper()==row['Hash']
print('hash ok')
print('restore',r('load','original')== (w/'original.txt').read_text(encoding='utf-8-sig').strip())
