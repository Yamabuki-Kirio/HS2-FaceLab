from engine.project import *
from engine.regions import GROUPS
p=Project(PROJECTS/'20261213-234626-b6128')
p.data['cursor']=1
p.select(p.current['ids'][6:8])
leader=p.current['selected'][0]
p.report=print
p.advance(locks=['眼睛','眉毛'],abmx=True)
print('round',p.current['depth'])
for i in p.current['ids'][1:]:
 c=p.item(i)
 assert np.array_equal(vals(c)[19:32],vals(p.item(leader))[19:32])
 assert c['lockDrift']<=.35
 print(i,round(c['lockDrift'],4))
p.select([p.current['ids'][7]])
print(p.export(p.current['selected'][0]),p.data['exports'][-1])
