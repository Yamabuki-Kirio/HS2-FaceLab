from engine.project import *
from engine.eyes import *
old=Project(PROJECTS/'20261214-000646-191f8')
src=old.item(old.current['best'])
p=Project.create(old.folder/'target.png',WORK/'eyeY0.png')
p.report=print
tmp=p.folder/'brown.png'
iris_copy(old.folder/'template.png',tmp,[.15,.109,.094],.665,.474)
tmp.replace(p.folder/'template.png')
p.data.update(template=digest(p.folder/'template.png'),target=old.data['target'],source=old.folder.name,source_id=src['id'],eye_template=True)
p.save()
x=vals(src)
z=np.array(src['extras'],dtype=np.float32)
t=time.monotonic()
with maker.session(p.template()):
    i=p.capture(x,[],1,'原眼形',z)
    ids=[i]
    goal=eye_shape(image(p.folder/'target.png'))
    ref=eye_shape(image(p.preview(i)))
    for k,(label,y) in enumerate(proposals(x,goal,ref)):
        key=p.capture(y,[i],1,label,z)
        p.item(key)['eyeError']=eye_error(eye_shape(image(p.preview(key))),goal)
        print(k+2,label,p.item(key)['eyeError'])
        ids.append(key)
    print('old',eye_error(eye_shape(image(old.preview(src['id']))),goal))
best=min(ids[1:],key=lambda k:p.item(k)['eyeError'])
p.data['rounds']=[dict(seed=1,ids=ids,selected=[best],best=best,first=best,depth=1,previous=-1,seconds=round(time.monotonic()-t,2),peakMiB=memory(),locks=[k for k in regions.GROUPS if k!='眼睛'],focus='眼睛')]
p.data['cursor']=0
p.save()
print(p.folder)

