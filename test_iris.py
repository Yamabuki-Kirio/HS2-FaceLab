from engine.project import *
from engine.periocular import *
p=Project(PROJECTS/'BrowEye-5021fcd')
p.report=print
print('lid card',p.export(p.current['best']))
p.focus('虹膜')
r=p.current
print('iris',[(p.item(i)['label'],np.round(p.item(i)['detailError'],3)) for i in r['ids']])
print('best',r['best'])
if r['best']!=r['ids'][0]:print('iris card',p.export(r['best']))
