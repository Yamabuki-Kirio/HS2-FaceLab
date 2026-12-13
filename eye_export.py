from engine.project import *
from engine.eyes import *
from engine.vision import detectors
p=Project(PROJECTS/'20261214-001250-a3cbc')
p.report=print
def local(path,part):
 rgb=image(path)
 mesh=detectors()[1].process(rgb).multi_face_landmarks[0]
 pts=np.array([(q.x*rgb.shape[1],q.y*rgb.shape[0]) for q in mesh.landmark])
 axis=pts[473]-pts[468]
 span=np.linalg.norm(axis)
 u=axis/span
 q=(pts-(pts[468]+pts[473])/2)@np.array([u,[-u[1],u[0]]]).T/span
 if part=='鼻子':
  return np.r_[q[[1,2,6,168],1],q[358,0]-q[129,0],q[327,0]-q[98,0],q[2,1]-q[1,1]]
 return np.r_[q[[0,13,17],1],q[291,0]-q[61,0],q[17,1]-q[0,1],(q[291,1]+q[61,1])/2-q[13,1],q[13,1]-q[0,1]]
for k in [8,2]:
 key=p.current['ids'][k]
 print(k+1,p.export(key),p.data['exports'][-1]['mae'])
for part in ['鼻子','嘴唇']:
 goal=local(p.folder/'target.png',part)
 p.focus(part)
 ids=p.current['ids']
 losses=[np.linalg.norm(local(p.preview(i),part)-goal) for i in ids]
 winner=ids[int(np.argmin(losses))]
 print(part,np.round(losses,4),winner)
 p.current['partLoss']=losses
 p.select([winner])
 if winner!=ids[0] and part=='嘴唇':print(p.export(winner))
p.data['cursor']=0
p.save()
