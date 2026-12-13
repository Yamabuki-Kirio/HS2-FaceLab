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

def capture_angle(name,yaw=0.0,pitch=0.0):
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

@contextlib.contextmanager
def session(template):
    token='backup_'+uuid.uuid4().hex[:12]
    old=parse(request('read'))
    oldextra=extras()
    capture(token+'_preview')
    request('save',token,token+'_preview')
    try:
        yield load(template)
    finally:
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
