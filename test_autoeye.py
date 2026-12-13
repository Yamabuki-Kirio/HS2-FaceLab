from engine.project import *
from engine.periocular import *
p=Project.create(PROJECTS/'BrowEye-5021fcd'/'target.png',WORK/'base.png')
p.report=print
print(p.folder)
p.advance()
print(p.data.get('detailTrace'),p.data.get('detailWarning'))
assert len(p.data['detailTrace'])==2
for i in p.current['ids']:
 assert p.preview(i).exists()
 assert p.iris(i).shape==(2,)
print('passed')
