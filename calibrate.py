from engine.maker import *
import json
with session('base') as x:
    capture('calBase')
    np.save(WORK/'calBase.npy',x)
    for i in range(54):
        for sign in [-1,1]:
            y=x.copy()
            y[i]+=sign*.18
            render('cal_%02d_%d'%(i,sign),y,.25)
        if i%10==0:print('slider',i,flush=True)
    render('calEnd',x)
print('restored')
