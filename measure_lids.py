from engine.project import *
from engine.eyes import iris_copy
p=Project(PROJECTS/'20261214-001250-a3cbc')
c=p.item(p.data['rounds'][0]['selected'][0])
tag='lids'+uid()[:6]
print(tag)
x=vals(c)
z=np.array(c['extras'],np.float32)
with maker.session(p.template()):
 for j in [22,23,24,25,26,27,28,29,30,31,59,60,61,62,63,20,19]:
    for s in [-1,1]:
        y=np.r_[x,z]
        y[j]+=s*(.105 if j>=59 else .19)
        maker.extras(y[59:])
        maker.render(tag+'_%s_%s'%(j,s),y[:59],.3)
    print(j,flush=True)
 for j in [70,71]:
    for s in [-1,1]:
        name=tag+'_%s_%s'%(j,s)
        iris_copy(p.folder/'template.png',WORK/(name+'tpl.png'),[.15,.109,.094],.665+(.085*s if j==71 else 0),.474+(.055*s if j==70 else 0))
        maker.load(name+'tpl')
        maker.extras(z)
        maker.render(name,x,.5)
    print(j,flush=True)
