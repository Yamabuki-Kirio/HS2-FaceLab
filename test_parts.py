from engine.project import *
from engine.periocular import *
p=Project(PROJECTS/'BrowEye-5021fcd')
p.report=print
p.focus('眉毛')
print('brow',[(p.item(i)['label'],np.round(p.item(i)['detailError'],3)) for i in p.current['ids']])
r=p.current
winner=min(r['ids'],key=lambda i:np.average(p.item(i)['detailError'],weights=[1,1,2]))
p.select([winner])
print('winner',winner)
print(p.export(winner))
p.focus('眼睑')
print('lids',[(p.item(i)['label'],np.round(p.item(i)['detailError'],3)) for i in p.current['ids']])
print('best',p.current['best'])
