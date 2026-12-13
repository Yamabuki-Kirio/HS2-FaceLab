from facelab import *
from engine.project import vals,np
from engine.periocular import iris_state
app=QApplication([])
w=Window()
p=Project(PROJECTS/'BrowEye-5021fcd')
w.attach(p)
w.resize(1180,875)
w.show()
app.processEvents()
print(w.part.currentText(),w.zoom.isChecked())
for k in range(3,len(p.data['rounds'])):
 w.jump(k)
 app.processEvents()
 r=p.current
 w.grab().save(str(WORK/('detail-%d.png'%k)))
 src=p.item(r['ids'][0])
 for i in r['ids']:
  c=p.item(i)
  changed=set(np.flatnonzero(vals(c)!=vals(src)))
  if r['focus'] in ['虹膜','眉毛']:assert not changed
  else:assert changed<=set(range(19,32))
  if r['focus'] in ['眼睑','虹膜']:assert np.allclose(src['extras'],c['extras'])
  if r['focus'] in ['眼睑','眉毛']:assert np.allclose(p.iris(i),p.iris(src['id']))
 print(k,r['focus'],r['best'],p.item(r['best']).get('detailError'),p.iris(r['best']))
for e in p.data['exports'][-2:]:
 path=p.folder/'exports'/e['file']
 print(e['id'],e['file'],e['mae'])
 assert np.allclose(p.iris(e['id']),iris_state(path))
print('UI PASS')
