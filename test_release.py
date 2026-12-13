from facelab import *
from engine import maker
from engine.project import digest
import numpy as np
app=QApplication([])
win=Window()
errors=[]
win.warn=lambda e:errors.append(str(e))
win.review=lambda:None
win.resize(1100,800)
win.show()
def wait():
    until=time.time()+240
    while win.worker:
        app.processEvents()
        time.sleep(.05)
        assert time.time()<until
    app.processEvents()
    assert not errors,errors
    print(win.status.text(),flush=True)
start=maker.parse(request('read'))
old=maker.extras()
win.photo=WORK/'front.png'
win.start()
wait()
print(win.p.folder,flush=True)
assert len(win.p.current['ids'])==9
win.tiles[1].click()
win.tiles[3].click()
win.locks['眼睛'].setChecked(True)
win.abmx.setChecked(True)
win.next.click()
wait()
assert win.p.current['depth']==2
win.tiles[6].click()
win.grab().save(str(WORK/'release-ui.png'))
win.out.click()
wait()
assert win.p.data['exports'][-1]['id']==win.p.current['selected'][0]
dialog=Review(win,win.p)
dialog.show()
app.processEvents()
dialog.grab().save(str(WORK/'release-review.png'))
dialog.close()
win.wide.click()
wait()
assert win.p.current['explore']
win.back.click()
assert win.p.current['depth']==2 and win.p.current['selected']==[win.p.current['ids'][6]]
win.p=Project(win.p.folder)
win.refresh()
assert win.out.isEnabled()
print(win.p.data['exports'],flush=True)
assert np.array_equal(maker.parse(request('read')),start) and np.allclose(maker.extras(),old)
print('PASS',flush=True)
