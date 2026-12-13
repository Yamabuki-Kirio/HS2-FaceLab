from engine.project import *
from engine.eyes import *
p=Project(PROJECTS/'20261214-000646-191f8')
c=p.item(p.current['best'])
x=vals(c)
print(np.round(eye_shape(image(p.folder/'target.png')),3))
print(np.round(eye_shape(image(p.preview(c['id']))),3))
iris_copy(p.folder/'template.png',WORK/'iris01.png',[.135,.092,.078],.72)
with maker.session('iris01'):
    maker.extras(c['extras'])
    for k,eye in enumerate([[.88,.07,.44,.18,.14,.49,.55,.46,.36,.51,.5,.4,.45],[.88,.07,.44,.25,.23,.38,.55,.46,.36,.48,.53,.4,.45],[.88,.06,.44,.22,.26,.56,.55,.46,.36,.42,.58,.4,.45]]):
        x[19:32]=eye
        path=maker.render('eye_trial'+str(k),x,.45)
        print(k,np.round(eye_shape(image(path)),3))
