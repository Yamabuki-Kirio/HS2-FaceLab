from .vision import detectors,image,cv2,np
from tools.cards import read,face,msgpack

def eye_shape(rgb):
    # Mirrored eye contours in an iris-centred, roll-corrected frame.
    faces=detectors()[1].process(rgb).multi_face_landmarks or []
    if len(faces)!=1:raise ValueError('眼部关键点不可用')
    p=np.array([(q.x*rgb.shape[1],q.y*rgb.shape[0]) for q in faces[0].landmark])
    axis=p[473]-p[468]
    span=np.linalg.norm(axis)
    u=axis/span
    q=(p-(p[468]+p[473])/2)@np.array([u,[-u[1],u[0]]]).T/span
    left=q[[133,157,159,161,33,163,145,154]]*[-1,1]
    right=q[[362,384,386,388,263,390,374,381]]
    contour=(left+right)*.5
    return np.r_[contour[:,0][[0,4]],contour[:,1],span/np.linalg.norm(p[234]-p[454]),contour[4,1]-contour[0,1]]

def iris_copy(src,dst,color,size,y=.507):
    data=src.read_bytes()
    b=read(src)[1]
    f=face(b)
    pack=lambda:msgpack.packb(f,use_single_float=True,use_bin_type=True)
    original=pack()
    if not b['Custom'].startswith(len(original).to_bytes(4,'little')+original) or data.count(original)!=1:
        raise ValueError('此卡的面部编码不支持安全修改虹膜')
    for pupil in f['pupil']:
        pupil['pupilColor'][:3]=color
        pupil['pupilW']=pupil['pupilH']=float(size)
    f['pupilY']=float(y)
    replacement=pack()
    if len(replacement)!=len(original):raise ValueError('虹膜数据长度不一致')
    with dst.open('xb') as out:out.write(data.replace(original,replacement,1))


def eye_error(a,b):
    scale=np.array([.024,.024,.018,.018,.018,.018,.018,.018,.018,.018,.024,.022])
    return float(np.sqrt(np.mean(((a-b)/scale)**2)))

def seed_eye(x,target,ref):
    y=x.copy()
    # A conservative prior to avoid fitting a narrow tilted slit to three scalar measurements.
    reg=np.array([x[19],x[20],x[21],.19,.21,.43,.53,.47,.34,.5,.52,.41,.46])
    reg[5]+=np.clip((-.06-target[-1])*2,-.14,.14)
    reg[3]+=np.clip((target[1]-target[0]-.43)*1.8,-.11,.23)
    reg[4]+=np.clip((target[8]-target[4]-.17)*2.2,-.12,.26)
    reg[1]+=np.clip((target[10]-ref[10])*2.8,-.14,.14)
    weight=np.array([0,.8,0,.72,.78,.93,.65,.65,.65,.92,.92,.65,.65])
    y[19:32]+=weight*(reg-y[19:32])
    return y

def proposals(x,goal,ref,repeat=False):
    base=seed_eye(x,goal,ref) if not repeat else x.copy()
    if repeat:
        base[20]+=np.clip((goal[10]-ref[10])*3,-.09,.09)
        base[24]+=np.clip((ref[-1]-goal[-1])*2,-.07,.07)
        base[23]+=np.clip(((goal[8]-goal[4])-(ref[8]-ref[4]))*2,-.08,.08)
    for title,delta in [('轮廓拟合',{}),('平缓眼尾',{24:-.105,29:-.04,28:.035}),('自然圆弧',{23:.14,30:.12,31:.09,22:.035}),('细长眼形',{22:.16,23:-.06,27:.07}),('收窄眼距',{20:-.11,26:.1,22:.04}),('舒展眼角',{24:-.06,26:.14,27:.1,28:-.06}),('柔和下睑',{23:.08,24:-.025,31:.24,30:-.09}),('眼睑弧度',{30:.22,31:-.16,24:.045,28:.08})]:
        y=base.copy()
        for j,d in delta.items():y[j]+=d*(.6 if repeat else 1)
        y[19:32]=np.clip(y[19:32],-.3,1.3)
        yield title,y
