from engine.fit import *
from engine.maker import session,render,WORK
import json
with session('base') as base:
    initial,v,t,m,crop=target(WORK/'front.png',base)
    print(m)
    best,h=optimize(initial,t,profile(WORK/'base.png'),lambda i,x:render('fit'+str(i),x))
    print([r['error'] for r in h])
    (WORK/'fit.json').write_text(json.dumps(h,indent=2))
