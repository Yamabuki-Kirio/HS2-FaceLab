from engine.maker import *
from tools.cards import read
from PIL import Image
def ext():return np.fromstring(request('extras'),sep=',',dtype=np.float32)
def setx(x):
    request('extras',','.join(map(str,x)))
    time.sleep(.8)
def diff(a,b):
    return abs(np.asarray(Image.open(a),float)-np.asarray(Image.open(b),float)).mean()
tag='ab'+uuid.uuid4().hex[:5]
with session('base'):
    print(tag,ext())
    names=request('info')
    (WORK/'bones.txt').write_text(names)
    x=ext()
    a=capture(tag+'A')
    y=x.copy()
    y[5:]=[1.15,1.2,1.15,1.12,1.12,1.05]
    setx(y)
    b=capture(tag+'B')
    print('bone delta',diff(a,b),ext())
    y[1]+=.1
    setx(y)
    c=capture(tag+'C')
    print('brow delta',diff(b,c))
    request('save',tag+'Card',tag+'C')
    print('kkex bytes',len(read(WORK/(tag+'Card.png'))[1].get('KKEx',b'')))
    load('base')
    print('base',ext())
    load(tag+'Card')
    d=capture(tag+'D')
    print('reload',ext(),'delta',diff(c,d))
