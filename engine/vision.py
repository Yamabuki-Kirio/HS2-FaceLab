import sys,functools
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageOps
from .fde import ROOT
sys.path.insert(0,str(ROOT/'vendor'))
import mediapipe as mp

@functools.lru_cache(maxsize=1)
def detectors():
    return (mp.solutions.face_detection.FaceDetection(model_selection=0,min_detection_confidence=.55),
            mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=2,refine_landmarks=True,min_detection_confidence=.55))

def image(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((1600,1600))
        return np.array(im)

FEATURES=['脸高','下巴长度','下颌宽度','眼距','眼宽','眼高','鼻宽','鼻长','嘴宽','嘴唇厚度','眉眼距','人中长度','颧部宽度']
def analyze(rgb):
    detector,mesh=detectors()
    detected=detector.process(rgb).detections or []
    if len(detected)!=1:raise ValueError('请使用仅含一张清晰正脸的照片')
    faces=mesh.process(rgb).multi_face_landmarks or []
    if len(faces)!=1:raise ValueError('无法稳定定位单张人脸')
    p=np.array([(q.x*rgb.shape[1],q.y*rgb.shape[0]) for q in faces[0].landmark])
    d=lambda i,j:np.linalg.norm(p[i]-p[j])
    eye=(p[468]+p[473])/2
    width=d(234,454)
    if width<72:raise ValueError('脸部区域太小')
    yaw=abs(d(1,234)-d(1,454))/width
    roll=np.degrees(np.arctan2(*(p[473]-p[468])[::-1]))
    pitch=np.linalg.norm(eye-p[1])/d(10,152)
    score=float(detected[0].score[0])
    points=p[[468,473,1,61,291]]
    target=np.array([[46.2946,51.6963],[81.5318,51.5014],[64.0252,71.7366],[49.5493,92.3655],[78.7299,92.2041]])*2
    a=points-points.mean(0)
    b=target-target.mean(0)
    u,_,vt=np.linalg.svd(a.T@b)
    rot=u@vt
    scale=((a@rot)*b).sum()/(a*a).sum()
    matrix=np.column_stack(((rot*scale).T,target.mean(0)-points.mean(0)@rot*scale))
    crop=cv2.warpAffine(rgb,matrix,(256,256))
    feat=np.array([d(10,152),d(17,152),d(172,397),d(468,473),(d(33,133)+d(362,263))/2,
        (d(159,145)+d(386,374))/2,d(129,358),np.linalg.norm(eye-p[2]),d(61,291),d(0,17),
        (d(105,159)+d(334,386))/2,d(2,0),d(123,352)])/width
    reliable=bool(score>=.75 and yaw<.16 and abs(roll)<20 and .09<pitch<.36 and min(d(159,145),d(386,374))/width>.018)
    return crop,feat,dict(confidence=score,yaw_proxy=float(yaw),roll=float(roll),pitch_proxy=float(pitch),reliable=reliable)
