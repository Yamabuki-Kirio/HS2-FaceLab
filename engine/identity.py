"""Lightweight CPU Face Identity Verification using OpenCV FaceRecognizerSF (SFace ONNX)."""
import functools
from pathlib import Path
import cv2
import numpy as np
from tools.client import ROOT
from .vision import detectors

MODEL_PATH = ROOT / 'models' / 'face_recognition_sface_2021dec.onnx'

# Standard ArcFace / SFace 112x112 5-point reference coordinates (left eye, right eye, nose, mouth corners)
_REF_5 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


@functools.lru_cache(maxsize=1)
def _model():
    if not MODEL_PATH.exists():
        return None
    try:
        return cv2.FaceRecognizerSF.create(str(MODEL_PATH), '')
    except Exception:
        return None


def available():
    return _model() is not None


def align_112(rgb):
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if len(res) != 1:
        return None
    lm = res[0].landmark
    src = np.array([(lm[i].x * rgb.shape[1], lm[i].y * rgb.shape[0]) for i in (468, 473, 1, 61, 291)], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, _REF_5)
    if M is None:
        return None
    aligned_rgb = cv2.warpAffine(rgb, M, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)


def embedding(rgb):
    sf = _model()
    if sf is None or rgb is None:
        return None
    face_bgr = align_112(rgb)
    if face_bgr is None:
        return None
    feat = sf.feature(face_bgr)
    return feat.copy()


def cosine(emb_a, emb_b):
    sf = _model()
    if sf is None or emb_a is None or emb_b is None:
        return None
    return float(sf.match(emb_a, emb_b, cv2.FaceRecognizerSF_FR_COSINE))


def similarity(rgb_a, rgb_b):
    return cosine(embedding(rgb_a), embedding(rgb_b))
