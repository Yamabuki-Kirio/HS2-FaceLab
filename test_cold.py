from facelab import *
from engine.maker import extras,parse
import numpy as np
app=QApplication([])
win=Window()
win.attach(Project(PROJECTS/'20261213-235749-a6273'))
win.show()
errors=[]
win.warn=lambda msg:errors.append(msg)
def wait(cancel=False):
    end=time.time()+260
    last=''
    while win.worker:
        app.processEvents()
        text=win.status.text()
        if text!=last:print(text,flush=True)
        last=text
        if cancel and '正在渲染 3' in text:
            win.stop.click()
            cancel=False
        time.sleep(.1)
        assert time.time()<end
    app.processEvents()
assert not ready()
win.wide.click()
wait(True)
print(errors,flush=True)
assert len(errors)==1 and '已取消' in errors[0]
assert win.p.current['depth']==2
assert np.allclose(extras()[5:],1)
errors.clear()
old=parse(request('read'))
p=Project.create(WORK/'front.png',WORK/'ab85818Card.png',True)
win.attach(p)
win.run(lambda:p.reference(WORK/'ab85818Card.png'))
wait()
assert not errors,errors
assert (p.folder/'reference.png').exists()
assert np.array_equal(old,parse(request('read')))
assert np.allclose(extras()[5:],1)
print('COLD START CANCEL REFERENCE PASS',flush=True)
