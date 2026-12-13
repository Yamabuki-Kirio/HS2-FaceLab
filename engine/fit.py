"""Conservative feedback from measured HS2 renders, in face-width units."""
import hashlib
import numpy as np
from .vision import image,analyze,ROOT
from .fde import native,predict

SCALE=np.array([.07,.04,.05,.05,.04,.025,.04,.045,.04,.02,.035,.035,.05])

def profile(template):
    key=hashlib.sha256(template.read_bytes()).hexdigest()
    for path in (ROOT/'models').glob('*.npz'):
        with np.load(path) as z:
            if str(z['sha'])==key and str(z['version'])=='0.3.0':
                return z['J'].copy()

def target(photo,base):
    crop,f,meta=analyze(image(photo))
    if not meta['reliable']:raise ValueError('姿态或检测置信度不适合自动拟合，请用清晰、睁眼、无遮挡的正脸照片')
    vec=predict(crop)
    return native(vec,base),vec,f,meta,crop

def loss(f,t):
    return float(np.sqrt(np.mean(((f-t)/SCALE)**2)))

def refine(x,f,t,J):
    a=J/SCALE[:,None]
    b=np.clip((t-f)/SCALE,-1.5,1.5)
    delta=a.T@np.linalg.solve(a@a.T+np.eye(len(t))*.5,b)
    y=x.copy()
    y[:54]=np.clip(x[:54]+np.clip(delta,-.13,.13),-.25,1.25)
    return y

def optimize(initial,t,J,render,iterations=3):
    best=initial.copy()
    err=float('inf')
    history=[]
    x=best
    for i in range(iterations+1):
        path=render(i,x)
        try:
            _,f,m=analyze(image(path))
        except ValueError:
            break
        if not m['reliable']:break
        score=loss(f,t)
        history.append(dict(step=i,error=score,values=x.tolist(),confidence=m['confidence']))
        if score>=err:break
        best=x.copy()
        err=score
        if J is None:break
        x=refine(best,f,t,J)
    return best,history
