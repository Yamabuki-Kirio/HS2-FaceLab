"""Native index ranges extracted by tools/groups.ps1; extra slots are brow and ABMX."""
import numpy as np
GROUPS={'脸型':[*range(5),*range(13,19),69],'下巴':[*range(5,13),64],
        '眼睛':[*range(19,32),67,68],'眉毛':[*range(59,64)],
        '鼻子':[*range(32,47),65],'嘴唇':[*range(47,54),66]}
MEASURES={'脸型':[0,2,12],'下巴':[1],'眼睛':[3,4,5],'眉毛':[10],'鼻子':[6,7],'嘴唇':[8,9]}
def inherit(x,anchor,locks):
    for name in locks:x[GROUPS[name]]=anchor[GROUPS[name]]
    return x
def jitter(z,rng,sigma,abmx):
    z=z.copy()
    z[:5]=np.clip(z[:5]+rng.normal(0,sigma*.35,5),-.2,1.2)
    if abmx:
        delta=rng.normal(0,sigma*.32,6)
        delta[4]=delta[3]
        z[5:]=np.where((z[5:]>=.8)&(z[5:]<=1.2),np.clip(z[5:]+delta,.8,1.2),z[5:])
    return z
