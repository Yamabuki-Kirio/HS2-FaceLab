from engine.project import *
p=Project(PROJECTS/'20261214-001250-a3cbc')
folder=PROJECTS/('BrowEye-'+uid()[:7])
shutil.copytree(p.folder,folder)
p=Project(folder)
p.data['cursor']=0
p.select([p.current['ids'][8]])
print(folder)
p.report=print
p.focus('眉眼联调')
r=p.current
print('before',r['before'])
for i in r['ids'][1:]:print(i,p.item(i)['label'],np.round(p.item(i)['detailError'],3))
print('best',r['best'])
