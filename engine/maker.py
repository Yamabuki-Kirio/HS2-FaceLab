"""Serial transactions with the HS2 Maker plugin."""
import time,uuid,contextlib
import numpy as np
from tools.client import WORK,request

def parse(text):
    x=np.fromstring(text,dtype=np.float32,sep=',')
    if x.shape!=(59,) or not np.isfinite(x).all():raise ValueError('滑块读取异常')
    return x

def capture(name):
    request('capture',name,0,.5,0,19,9)
    return WORK/(name+'.png')

def capture_verified(name,yaw=0.0,pitch=0.0,retries=2):
    """Capture portrait and guard against accidental HS2 blink frames using eye aspect ratio."""
    from .vision import detectors,image
    best_p=None
    best_ear=-1.0
    det=detectors()[1]
    for k in range(max(1,int(retries)+1)):
        request('capture',name,0,.5,0,19,9,yaw,pitch)
        p=WORK/(name+'.png')
        ear=0.35
        try:
            rgb=image(p)
            res=det.process(rgb).multi_face_landmarks or []
            if res:
                pts=np.array([(lm.x*512.0,lm.y*512.0) for lm in res[0].landmark],dtype=np.float32)
                ear_l=abs(float(pts[145,1]-pts[159,1]))/max(float(np.linalg.norm(pts[133]-pts[33])),8.0)
                ear_r=abs(float(pts[374,1]-pts[386,1]))/max(float(np.linalg.norm(pts[263]-pts[362])),8.0)
                ear=0.5*(ear_l+ear_r)
        except Exception:
            ear=0.35
        if ear>best_ear:
            best_ear=ear
            best_p=p
        if ear>=0.23 or k>=int(retries):
            return best_p
        time.sleep(0.25)
        request('pose','lock')
        time.sleep(0.15)
    return best_p

def capture_angle(name,yaw=0.0,pitch=0.0):
    if abs(float(yaw))<35.0:
        return capture_verified(name,yaw=yaw,pitch=pitch)
    request('capture',name,0,.5,0,19,9,yaw,pitch)
    return WORK/(name+'.png')

def apply(x):
    y=parse(request('apply',','.join(map(str,np.asarray(x,dtype=np.float32)))))
    if not np.allclose(y,x,atol=1e-6,rtol=0):raise RuntimeError('滑块写入不一致')
    return y

def render(name,x,delay=.32):
    apply(x)
    time.sleep(delay)
    return capture(name)

def load(name):
    request('load',name)
    time.sleep(1.4)
    request('pose','lock')
    time.sleep(.8)
    return parse(request('read'))

_SESSION={'depth':0,'template':None}

@contextlib.contextmanager
def session(template):
    if _SESSION['depth']>0:
        _SESSION['depth']+=1
        try:
            if _SESSION['template']!=template:
                cur=load(template)
                _SESSION['template']=template
            else:
                cur=parse(request('read'))
            yield cur
        finally:
            _SESSION['depth']-=1
        return
    token='backup_'+uuid.uuid4().hex[:12]
    old=parse(request('read'))
    oldextra=extras()
    capture(token+'_preview')
    request('save',token,token+'_preview')
    _SESSION['depth']=1
    _SESSION['template']=template
    try:
        yield load(template)
    finally:
        _SESSION['depth']=0
        _SESSION['template']=None
        request('pose','release')
        request('load',token)
        time.sleep(1.5)
        if not np.array_equal(old,parse(request('read'))) or not np.allclose(oldextra,extras(),atol=1e-5):
            raise RuntimeError('角色恢复核验失败，备份 '+token)

def extras(values=None):
    args=[] if values is None else [','.join(map(str,np.asarray(values,dtype=np.float32)))]
    x=np.fromstring(request('extras',*args),dtype=np.float32,sep=',')
    if x.shape!=(11,) or not np.isfinite(x).all():raise ValueError('眉毛或 ABMX 状态异常')
    if values is not None and not np.allclose(x,values,atol=1e-6,rtol=0):raise ValueError('扩展参数写入失败')
    return x
