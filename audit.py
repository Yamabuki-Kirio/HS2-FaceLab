from engine.project import *
from engine.regions import GROUPS
from tools.cards import read,face
from tools.client import WORK
p=Project(PROJECTS/'20261213-235749-a6273')
assert len(p.data['rounds'])==3
assert p.current['depth']==2
for k,r in enumerate(p.data['rounds']):
 assert len(set(r['ids']))==9
 for i in r['ids']:
  c=p.item(i)
  assert len(c['values'])==59 and len(c['extras'])==11 and c['template']==p.data['template']
  assert all(q in p.data['candidates'] for q in c['parents'])
  assert Image.open(p.preview(i)).size==(512,512)
  if k and i!=r['ids'][0]:
   for g in r['locks']:
    full=lambda a:np.r_[vals(a),a['extras']][GROUPS[g]]
    assert np.allclose(full(c),full(p.item(r['ids'][0])))
   if r['locks']:assert c['lockDrift']<=.35
 print(k+1,r['seconds'],r['peakMiB'],r['locks'],r['explore'])
for e in p.data['exports']:
 card=p.folder/'exports'/e['file']
 assert digest(card)==e['hash']
 assert digest(card.with_name(card.stem+'_reload.png'))==e['reload_hash']
 n,b=read(card)
 assert np.array_equal(np.array(face(b)['shapeValueFace'],np.float32),vals(p.item(e['id'])))
 assert card.read_bytes()[:n]==(WORK/(card.stem+'_preview.png')).read_bytes()
 assert 'KKABMPlugin.ABMData' in msgpack.unpackb(b['KKEx'],strict_map_key=False)
 print('Verified',card.name,e['mae'])
print('PASS')
