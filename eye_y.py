from engine.project import *
from engine.eyes import *
p=Project(PROJECTS/'20261214-000646-191f8')
c=p.item(p.current['best'])
x=vals(c)
x[19:32]=[.9,.03,.44,.12,.18,.39,.56,.46,.28,.5,.52,.41,.47]
with maker.session('iris01'):
 for k,y in enumerate([.42,.59]):
    name='eyeY'+str(k)
    iris_copy(p.folder/'template.png',WORK/(name+'.png'),[.17,.126,.103],.66,y)
    maker.load(name)
    maker.extras(c['extras'])
    maker.render(name+'out',x,.5)
