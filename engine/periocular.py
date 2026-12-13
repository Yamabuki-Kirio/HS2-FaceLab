"""Front-facing eye measurements, mirrored and normalized by inter-ocular scale."""
from .vision import detectors,np,cv2,image
from .eyes import eye_shape

def features(rgb):
    res=detectors()[1].process(rgb).multi_face_landmarks or []
    if len(res)!=1:raise ValueError('需要单人正脸')
    p=np.array([(pt.x*rgb.shape[1],pt.y*rgb.shape[0]) for pt in res[0].landmark])
    axis=p[263]-p[33]
    unit=axis/np.linalg.norm(axis)
    scale=np.linalg.norm(p[234]-p[454])
    q=(p-(p[33]+p[263])/2)@np.array([unit,[-unit[1],unit[0]]]).T/scale
    # Average registration of both eyes from inner corner to temple.
    def pair(l,r):return (q[l]*[-1,1]+q[r])/2
    upper=pair([133,157,158,159,160,161,33],[362,384,385,386,387,388,263])
    lower=pair([133,154,153,145,144,163,33],[362,381,380,374,373,390,263])
    brow0=pair([55,65,52,53,46],[285,295,282,283,276])
    brow1=pair([107,66,105,63,70],[336,296,334,293,300])
    brow=(brow0+brow1)/2
    iris=pair(468,473)
    w=upper[-1,0]-upper[0,0]
    h=lower[3,1]-upper[3,1]
    if w<.08 or h<.015:raise ValueError('眼部太小或闭眼')
    diam=(np.linalg.norm(q[469]-q[471])+np.linalg.norm(q[474]-q[476]))/2
    return np.r_[w,upper[0,0],upper[0,1],upper[1:6,1],lower[1:6,1],
                 (lower-upper)[[2,3,4],1],h/w,
                 (iris[0]-upper[0,0])/w,(iris[1]-upper[3,1])/h,diam/w,
                 brow[0,0],brow[-1,0],brow[:,1],(brow0-brow1)[:,1].mean(),
                 brow[[0,2,4],1]-upper[[0,3,6],1]]

from .fde import ROOT
from tools.cards import read,face,msgpack
from pathlib import Path
import hashlib
SIGMA=np.array([.009,.012,.008]+[.009]*10+[.007]*3+[.038,.025,.043,.033]+[.018,.02]+[.012]*5+[.009]+[.017]*3)
def metrics(f,target):
    d=((f-target)/SIGMA)**2
    return [float(np.sqrt(np.mean(block))) for block in (d[:17],d[17:20],d[20:])]
def loss(f,target,part='眉眼联调'):
    scores=metrics(f,target)
    return {'眼睑':scores[0],'虹膜':scores[1],'眉毛':scores[2]}.get(part,float(np.mean(scores)))

def solve(f,target,part):
    with np.load(ROOT/'models/eyes.npz') as model:
        A=model['J'].copy()
        idx=model['indices']
    # Suppress cross-coupling caused by the tracker moving after a texture update.
    A[:20,(idx>=59)&(idx<64)]=0
    A[20:,idx>=70]=0
    A[:17,idx==70]=0
    A[17:20,:][:,~np.isin(idx,[20,22,23,24,25,70,71])]=0
    A[20:,:][:,idx<59]=0
    rows={'眉眼联调':slice(None),'眼睑':slice(0,17),'虹膜':slice(17,20),'眉毛':slice(20,None)}[part]
    mask={'眉眼联调':idx!=19,'眉毛':(idx>=59)&(idx<64),'虹膜':idx>=70,'眼睑':(idx<59)&(idx!=19)}[part]
    limits=np.array([.05 if j==70 else .09 if j==71 else .13 if j>=59 else .18 for j in idx])
    a=(A*limits/SIGMA[:,None])[rows][:,mask]
    b=((target-f)/SIGMA)[rows]
    d=np.linalg.solve(a.T@a+np.eye(a.shape[1])*.24,a.T@b)
    out=np.zeros(72)
    out[idx[mask]]=np.clip(d,-1,1)*limits[mask]
    return out

def iris_state(path):
    f=face(read(path)[1])
    return np.array([f['pupilY'],f['pupil'][0]['pupilW']])

def variant(src,work,state):
    # Modify fixed-width numeric fields only, preserving relative left/right differences.
    f=face(read(src)[1])
    old=iris_state(src)
    if np.allclose(state,old,atol=1e-6):return None
    pack=lambda:msgpack.packb(f,use_single_float=True,use_bin_type=True)
    before=pack()
    raw=src.read_bytes()
    if raw.count(before)!=1:raise ValueError('此模板不支持等长虹膜修改，请使用官方模板')
    f['pupilY']=float(state[0])
    for eye in f['pupil']:
        for key in ['pupilW','pupilH']:eye[key]=float(eye[key]+state[1]-old[1])
    after=pack()
    if len(before)!=len(after):raise ValueError('虹膜字段长度改变')
    data=raw.replace(before,after,1)
    name='iris_'+hashlib.sha256(data).hexdigest()[:22]
    path=work/(name+'.png')
    if not path.exists():
        with path.open('xb') as handle:handle.write(data)
    if path.read_bytes()!=data:raise ValueError('虹膜模板校验失败')
    return name

def variants(anchor,f,target,part):
    delta=solve(f,target,part)
    base=anchor+delta
    options={
    '眉眼联调':[('照片拟合',{}),('收窄眼睑',{23:-.085,31:-.09}),('上睑弧度',{30:-.18,28:-.05}),('舒展眼裂',{22:.1,26:.06}),('眉峰平缓',{63:-.075,60:-.04}),('虹膜偏低',{70:-.025}),('虹膜偏高',{70:.024}),('小虹膜',{71:-.05})],
    '眉毛':[('照片眉形',{}),('抬高眉头',{63:.09}),('降低眉头',{63:-.09}),('眉尾延长',{61:.12}),('眉形偏细',{62:-.15}),('眉形偏粗',{62:.15}),('上移眉线',{60:.07}),('下移眉线',{60:-.07})],
    '虹膜':[('视线拟合',{}),('上移一级',{70:.02}),('下移一级',{70:-.02}),('上移二级',{70:.04}),('下移二级',{70:-.04}),('缩小',{71:-.055}),('放大',{71:.055}),('下移缩小',{71:-.04,70:-.016})],
    '眼睑':[('眼睑拟合',{}),('水平延长',{22:.12}),('水平收短',{22:-.12}),('开口收窄',{23:-.12}),('开口加宽',{23:.12}),('上睑调整',{30:-.2}),('下睑调整',{31:.2}),('内外眦调整',{26:.15,27:-.1,28:-.06})]}
    for label,offset in options[part]:
        y=base.copy()
        for j,d in offset.items():y[j]+=d
        changed=np.flatnonzero(y!=anchor)
        for j in changed:
            y[j]=np.clip(y[j],*( (.30,.72) if j==70 else (.32,1.02) if j==71 else (-.2,1.2)))
        yield label,y
