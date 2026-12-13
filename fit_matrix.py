from engine.vision import *
import hashlib,json
w=ROOT/'workspace'
def measure(n):
    _,f,meta=analyze(image(w/(n+'.png')))
    if not meta['reliable']:print('low',n,meta)
    scores.append(meta['confidence'])
    return f
scores=[]
base=measure('calBase')
end=measure('calEnd')
pairs=np.array([[measure('cal_%02d_%d'%(i,s)) for s in (-1,1)] for i in range(54)])
neg,pos=pairs.transpose(1,2,0)
slope=(pos-neg)/.36
noise=np.abs((pos+neg)/2-base[:,None])
stable=(np.abs(pos-neg)>np.maximum(.003,noise*2.5))
J=np.where(stable,slope,0.)
print('scores',len(scores),min(scores),'drift',np.max(abs(base-end)))
for name,row in zip(FEATURES,J):
 print(name,[(int(i),round(row[i],3)) for i in np.argsort(-np.abs(row))[:3] if row[i]])
print('active',np.where(np.any(stable,axis=0))[0])
key=hashlib.sha256((w/'base.png').read_bytes()).hexdigest()
folder=ROOT/'models'
folder.mkdir(exist_ok=True)
np.savez(folder/'base.npz',J=J,base=base,values=np.load(w/'calBase.npy'),sha=key,profiles=pairs,confidence=scores,version='0.3.0')
