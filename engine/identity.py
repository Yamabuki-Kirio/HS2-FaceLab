"""Dual-model CPU Face Identity Engine (SFace + InsightFace ArcFace ResNet50) & Regional Structure Similarity."""
import functools
import cv2
import numpy as np
from tools.client import ROOT
from .vision import detectors

SFACE_PATH = ROOT / 'models' / 'face_recognition_sface_2021dec.onnx'
ARCFACE_PATHS = [
    ROOT / 'models' / 'w600k_r50.onnx',
    ROOT / 'models' / 'w600k_mbf.onnx',
]

# Standard ArcFace / SFace 112x112 5-point reference coordinates (left eye, right eye, nose, mouth corners)
_REF_5 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


@functools.lru_cache(maxsize=1)
def _sface_model():
    if not SFACE_PATH.exists():
        return None
    try:
        return cv2.FaceRecognizerSF.create(str(SFACE_PATH), '')
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _arcface_net():
    for path in ARCFACE_PATHS:
        if path.exists():
            try:
                net = cv2.dnn.readNetFromONNX(str(path))
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                return net, path.name
            except Exception:
                pass
    return None, None


def model_info():
    _, arc_name = _arcface_net()
    return dict(
        sface=SFACE_PATH.name if _sface_model() is not None else None,
        arcface=arc_name,
    )


def available():
    return (_sface_model() is not None) or (_arcface_net()[0] is not None)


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


def sface_embedding(rgb):
    sf = _sface_model()
    if sf is None or rgb is None:
        return None
    face_bgr = align_112(rgb)
    if face_bgr is None:
        return None
    return sf.feature(face_bgr).copy()


def arcface_embedding(rgb):
    net, _ = _arcface_net()
    if net is None or rgb is None:
        return None
    face_bgr = align_112(rgb)
    if face_bgr is None:
        return None
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = np.ascontiguousarray(((face_rgb - 127.5) / 127.5).transpose(2, 0, 1)[None], dtype=np.float32)
    net.setInput(blob)
    vec = net.forward().reshape(-1).astype(np.float32)
    nrm = float(np.linalg.norm(vec))
    if nrm < 1e-6 or not np.isfinite(vec).all():
        return None
    return vec / nrm


def dual_embedding(rgb):
    if rgb is None:
        return None
    face_bgr = align_112(rgb)
    if face_bgr is None:
        return None
    out = {}
    sf = _sface_model()
    if sf is not None:
        out['sface'] = sf.feature(face_bgr).copy()
    net, _ = _arcface_net()
    if net is not None:
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = np.ascontiguousarray(((face_rgb - 127.5) / 127.5).transpose(2, 0, 1)[None], dtype=np.float32)
        net.setInput(blob)
        vec = net.forward().reshape(-1).astype(np.float32)
        nrm = float(np.linalg.norm(vec))
        if nrm >= 1e-6 and np.isfinite(vec).all():
            out['arcface'] = vec / nrm
    return out if out else None


def dual_similarity(emb_a, emb_b):
    if emb_a is None or emb_b is None:
        return None
    if not isinstance(emb_a, dict) or not isinstance(emb_b, dict):
        sf = _sface_model()
        if sf is None:
            return None
        val = float(sf.match(emb_a, emb_b, cv2.FaceRecognizerSF_FR_COSINE))
        return dict(sface=val, arcface=val, ensemble=val)

    s_val = None
    a_val = None
    sf = _sface_model()
    if sf is not None and 'sface' in emb_a and 'sface' in emb_b:
        s_val = float(sf.match(emb_a['sface'], emb_b['sface'], cv2.FaceRecognizerSF_FR_COSINE))
    if 'arcface' in emb_a and 'arcface' in emb_b:
        a_val = float(np.dot(emb_a['arcface'], emb_b['arcface']))

    if s_val is not None and a_val is not None:
        ens = 0.40 * s_val + 0.60 * a_val
    elif a_val is not None:
        ens = a_val
    elif s_val is not None:
        ens = s_val
    else:
        return None
    return dict(
        sface=s_val if s_val is not None else ens,
        arcface=a_val if a_val is not None else ens,
        ensemble=float(ens),
    )


def embedding(rgb):
    return dual_embedding(rgb)


def cosine(emb_a, emb_b):
    res = dual_similarity(emb_a, emb_b)
    return None if res is None else float(res['ensemble'])


def similarity(rgb_a, rgb_b):
    return cosine(dual_embedding(rgb_a), dual_embedding(rgb_b))


def detailed_similarity(rgb_a, rgb_b):
    return dual_similarity(dual_embedding(rgb_a), dual_embedding(rgb_b))


def _align_512(rgb):
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if len(res) != 1:
        return None
    lm = res[0].landmark
    src = np.array([
        (lm[468].x * rgb.shape[1], lm[468].y * rgb.shape[0]),
        (lm[473].x * rgb.shape[1], lm[473].y * rgb.shape[0]),
    ], dtype=np.float32)
    dst = np.array([[196.0, 230.0], [316.0, 230.0]], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, dst)
    if M is None:
        return None
    return cv2.warpAffine(rgb, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _grad_cosine(gray_a, gray_b):
    ga_x = cv2.Sobel(gray_a, cv2.CV_32F, 1, 0, ksize=3)
    ga_y = cv2.Sobel(gray_a, cv2.CV_32F, 0, 1, ksize=3)
    gb_x = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
    gb_y = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
    va = np.concatenate([ga_x.reshape(-1), ga_y.reshape(-1)])
    vb = np.concatenate([gb_x.reshape(-1), gb_y.reshape(-1)])
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def regional_scores(target_rgb, cand_rgb):
    ta = _align_512(target_rgb)
    ca = _align_512(cand_rgb)
    if ta is None or ca is None:
        return None
    tg = cv2.cvtColor(ta, cv2.COLOR_RGB2GRAY).astype(np.float32)
    cg = cv2.cvtColor(ca, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return dict(
        eyes=_grad_cosine(tg[185:265, 145:367], cg[185:265, 145:367]),
        nose=_grad_cosine(tg[230:335, 210:302], cg[230:335, 210:302]),
        mouth=_grad_cosine(tg[330:450, 185:327], cg[330:450, 185:327]),
    )
