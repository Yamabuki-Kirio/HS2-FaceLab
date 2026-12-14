"""Dual-model CPU Face Identity Engine (SFace + InsightFace ArcFace ResNet50) & Regional Structure Similarity."""
from collections import OrderedDict
import functools
import hashlib
import cv2
import numpy as np
from tools.client import ROOT
from .vision import detectors

_CACHE_MAX = 24
_ALIGN112_CACHE = OrderedDict()
_EMB_CACHE = OrderedDict()
_ALIGN512_CACHE = OrderedDict()
_REG_CACHE = OrderedDict()


def image_key(rgb):
    """Fast lossless content key for bounding/caching image-derived features."""
    if rgb is None:
        return None
    arr = np.ascontiguousarray(rgb)
    h = hashlib.blake2b(arr.view(np.uint8), digest_size=12).digest()
    return (h, arr.shape, str(arr.dtype))


def cache_get(cache, key):
    if key is None or key not in cache:
        return False, None
    cache.move_to_end(key)
    return True, cache[key]


def cache_put(cache, key, val, limit=_CACHE_MAX):
    if key is None:
        return val
    cache[key] = val
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)
    return val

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
    key = image_key(rgb)
    hit, val = cache_get(_ALIGN112_CACHE, key)
    if hit:
        return None if val is None else val.copy()
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if len(res) != 1:
        cache_put(_ALIGN112_CACHE, key, None)
        return None
    lm = res[0].landmark
    src = np.array([(lm[i].x * rgb.shape[1], lm[i].y * rgb.shape[0]) for i in (468, 473, 1, 61, 291)], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, _REF_5)
    if M is None:
        cache_put(_ALIGN112_CACHE, key, None)
        return None
    aligned_rgb = cv2.warpAffine(rgb, M, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    out = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)
    cache_put(_ALIGN112_CACHE, key, out.copy())
    return out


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
    key = image_key(rgb)
    hit, val = cache_get(_EMB_CACHE, key)
    if hit:
        return None if val is None else {k: v.copy() for k, v in val.items()}
    face_bgr = align_112(rgb)
    if face_bgr is None:
        cache_put(_EMB_CACHE, key, None)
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
    res = out if out else None
    cache_put(_EMB_CACHE, key, None if res is None else {k: v.copy() for k, v in res.items()})
    return res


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
    key = image_key(rgb)
    hit, val = cache_get(_ALIGN512_CACHE, key)
    if hit:
        return None if val is None else val.copy()
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if len(res) != 1:
        cache_put(_ALIGN512_CACHE, key, None)
        return None
    lm = res[0].landmark
    src = np.array([
        (lm[468].x * rgb.shape[1], lm[468].y * rgb.shape[0]),
        (lm[473].x * rgb.shape[1], lm[473].y * rgb.shape[0]),
    ], dtype=np.float32)
    dst = np.array([[196.0, 230.0], [316.0, 230.0]], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, dst)
    if M is None:
        cache_put(_ALIGN512_CACHE, key, None)
        return None
    out = cv2.warpAffine(rgb, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    cache_put(_ALIGN512_CACHE, key, out.copy())
    return out


def _unit_grad_vec(patch):
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    v = np.concatenate([gx.reshape(-1), gy.reshape(-1)])
    n = float(np.linalg.norm(v))
    return (v / n) if n >= 1e-6 else None


def _regional_grad_vecs(rgb):
    key = image_key(rgb)
    hit, val = cache_get(_REG_CACHE, key)
    if hit:
        return val
    al = _align_512(rgb)
    if al is None:
        cache_put(_REG_CACHE, key, None)
        return None
    g = cv2.cvtColor(al, cv2.COLOR_RGB2GRAY).astype(np.float32)
    vecs = (
        _unit_grad_vec(g[185:265, 145:367]),
        _unit_grad_vec(g[230:335, 210:302]),
        _unit_grad_vec(g[330:450, 185:327]),
    )
    cache_put(_REG_CACHE, key, vecs)
    return vecs


def regional_scores(target_rgb, cand_rgb):
    tv = _regional_grad_vecs(target_rgb)
    cv = _regional_grad_vecs(cand_rgb)
    if tv is None or cv is None:
        return None
    return dict(
        eyes=float(np.dot(tv[0], cv[0])) if (tv[0] is not None and cv[0] is not None) else 0.0,
        nose=float(np.dot(tv[1], cv[1])) if (tv[1] is not None and cv[1] is not None) else 0.0,
        mouth=float(np.dot(tv[2], cv[2])) if (tv[2] is not None and cv[2] is not None) else 0.0,
    )
