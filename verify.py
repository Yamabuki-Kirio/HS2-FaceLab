from tools.client import request as r, WORK as w
from tools.cards import read,face
import numpy as np
from PIL import Image
import time,json,hashlib,sys
prefix=sys.argv[1]
def photo(key):
 name=prefix+key
 time.sleep(.55)
 r('capture',name,0,.5,0,19,9)
 return np.asarray(Image.open(w/(name+'.png')),dtype=float)
def load(name):
 r('load',name)
 time.sleep(1.5)
 print('pose',r('pose','lock'))
 time.sleep(.8)
 return r('read')
def check(x,y):
 return round(float(np.abs(x[125:410,125:387]-y[125:410,125:387]).mean()),4)
def path(s):return w/(prefix+s+'.png')
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if not(k=='ExtendedSaveData' and v is None)}
 if isinstance(x,list):return list(map(clean,x))
 return x
start=r('read')
photo('start')
r('save',prefix+'orig',prefix+'start')
try:
 a=load('base')
 A=photo('A')
 r('save',prefix+'control',prefix+'A')
 b=a.split(',')
 b[0]='0.94'
 b=','.join(b)
 assert r('apply',b)==b
 B=photo('B')
 assert r('apply',a)==a
 A2=photo('A2')
 assert r('apply',b)==b
 r('save',prefix+'card',prefix+'B')
 assert load('base')==a
 assert load(prefix+'card')==b
 B2=photo('B2')
 print('MAE AB AA2 BB2',check(A,B),check(A,A2),check(B,B2))
 n,out=read(path('card'))
 assert path('card').read_bytes()[:n]==path('B').read_bytes()
 _,ctrl=read(path('control'))
 _,base=read(w/'base.png')
 for label,t in [('control',ctrl),('source',base)]:
  x,y=clean(face(t)),clean(face(out))
  print(label,'blocks',sorted(k for k in t.keys()|out.keys() if t.get(k)!=out.get(k)))
  print(label,'face',sorted(k for k in x.keys()|y.keys() if x.get(k)!=y.get(k)))
  assert [i for i,(u,v) in enumerate(zip(x['shapeValueFace'],y['shapeValueFace'])) if u!=v]==[0]
 for row in json.loads((w/'base-hash.json').read_text(encoding='utf-8-sig')):
  assert hashlib.sha256(__import__('pathlib').Path(row['Path']).read_bytes()).hexdigest().upper()==row['Hash']
 print('hash, cover and values OK')
finally:
 r('pose','release')
 r('load',prefix+'orig')
 time.sleep(1.5)
 print('restored',r('read')==start)
