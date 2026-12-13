from engine.project import *
from engine.periocular import *
p=Project(PROJECTS/'20261214-001250-a3cbc')
tag='lidsaa2d46'
indices=[22,23,24,25,26,27,28,29,30,31,59,60,61,62,63,20,19,70,71]
J=[]
for j in indices:
 pair=[features(image(WORK/(tag+'_%s_%s.png'%(j,s)))) for s in [-1,1]]
 step={70:.055,71:.085}.get(j,.105 if j>=59 else .19)
 delta=(pair[1]-pair[0])/(2*step)
 J.append(delta)
 print(j,np.round(delta[[0,2,14,17,18,19,20,21,22,24,26,27]],3))
np.savez('models/eyes.npz',J=np.array(J).T,indices=indices)
