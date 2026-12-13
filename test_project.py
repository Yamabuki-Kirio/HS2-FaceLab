from engine.project import *
p=Project.create(WORK/'front.png',WORK/'base.png')
print(p.folder)
p.report=print
p.advance()
a=p.current['ids']
p.select([a[3],a[1]])
p.advance()
b=p.current['ids']
assert b[0]==a[3] and len(set(b))==9 and p.item(b[6])['parents']==[a[3],a[1]]
p=Project(p.folder)
p.select([b[6]])
print(p.export(b[6]),p.data['exports'])
p.back()
assert p.current['ids']==a and p.current['selected']==[a[3],a[1]]
print('verified',[(x['seconds'],x['peakMiB']) for x in p.data['rounds']])
