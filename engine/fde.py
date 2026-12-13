"""FDE compatible CPU inference (54 native sliders + 30 facial ABMX bones)."""
from pathlib import Path
import functools
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / 'Facial.Data.Extractor(FDE)v3.1.0/FDE/_internal/src'

FDE_BONES = [
    'cf_J_FaceLow_s', 'cf_J_FaceUp_ty', 'cf_J_FaceUp_tz',
    'cf_J_Chin_rs', 'cf_J_ChinLow', 'cf_J_ChinTip_s',
    'cf_J_CheekUp_L', 'cf_J_CheekUp_R', 'cf_J_CheekLow_L', 'cf_J_CheekLow_R',
    'cf_J_Eye_s_L', 'cf_J_Eye_s_R',
    'cf_J_Eye01_s_L', 'cf_J_Eye01_s_R', 'cf_J_Eye02_s_L', 'cf_J_Eye02_s_R',
    'cf_J_Eye03_s_L', 'cf_J_Eye03_s_R', 'cf_J_Eye04_s_L', 'cf_J_Eye04_s_R',
    'cf_J_NoseBase_trs', 'cf_J_NoseBase_s', 'cf_J_Nose_tip', 'cf_J_NoseBridge_t',
    'cf_J_MouthBase_tr', 'cf_J_MouthMove', 'cf_J_Mouth_L', 'cf_J_Mouth_R',
    'cf_J_Mouthup', 'cf_J_MouthLow',
]

_REVERSE_10 = np.array([1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0], dtype=np.float32)


@functools.lru_cache(maxsize=1)
def network():
    net = cv2.dnn.readNetFromONNX(str(SRC / 'weights/model.onnx'))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


@functools.lru_cache(maxsize=1)
def _meta():
    face_stats = json.loads((SRC / 'face_data_utils/statistical_face_data.json').read_text(encoding='utf8'))
    bone_stats = json.loads((SRC / 'face_data_utils/statistical_bone_data.json').read_text(encoding='utf8'))
    flags = json.loads((SRC / 'face_data_utils/parameter_flags.json').read_text(encoding='utf8'))
    return face_stats, bone_stats, flags


def predict(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError('需要 RGB 8 位人脸图像')
    face = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    tensor = np.ascontiguousarray(face.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    net = network()
    net.setInput(tensor, 'image')
    vector = net.forward('vector').reshape(-1).copy()
    if len(vector) != 205 or not np.isfinite(vector).all():
        raise ValueError('FDE 模型输出异常')
    return vector


def native(vector, template):
    if len(template) != 59 or len(vector) != 205:
        raise ValueError('面部参数维度不匹配')
    face_stats, _, _ = _meta()
    result = np.array(template, dtype=np.float32, copy=True)
    for i in range(54):
        row = face_stats[str(i)]
        result[i] = np.clip(row['min'] + vector[i] * (row['max'] - row['min']), -0.35, 1.35)
    if not np.isfinite(result).all():
        raise ValueError('面部参数无效')
    return result


def default_abmx():
    return {name: np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32) for name in FDE_BONES}


def decode_full(vector, template_59, bone_strength=1.0):
    """Decode full 205-dim FDE vector into (59 native sliders, 30-bone ABMX dict)."""
    sliders = native(vector, template_59)
    _, bone_stats, flags = _meta()
    raw = np.zeros(300, dtype=np.float32)
    for bi, name in enumerate(FDE_BONES):
        raw[bi * 10:bi * 10 + 4] = 1.0  # scale=[1,1,1], length=1

    ptr = 54
    for bi, name in enumerate(FDE_BONES):
        f_bone = flags[name]
        s_bone = bone_stats[name]
        is_right = name.endswith('_R')
        is_left = name.endswith('_L')
        slots = [
            (f_bone['scale']['x'], s_bone['scale']['x'], 0),
            (f_bone['scale']['y'], s_bone['scale']['y'], 1),
            (f_bone['scale']['z'], s_bone['scale']['z'], 2),
            (f_bone['length'], s_bone['length'], 3),
            (f_bone['position']['x'], s_bone['position']['x'], 4),
            (f_bone['position']['y'], s_bone['position']['y'], 5),
            (f_bone['position']['z'], s_bone['position']['z'], 6),
            (f_bone['rotation']['x'], s_bone['rotation']['x'], 7),
            (f_bone['rotation']['y'], s_bone['rotation']['y'], 8),
            (f_bone['rotation']['z'], s_bone['rotation']['z'], 9),
        ]
        for fl, st, off in slots:
            idx = bi * 10 + off
            if is_right:
                continue
            if fl:
                val = st['min'] + float(vector[ptr]) * (st['max'] - st['min'])
                # Physiological guard so out-of-domain photos cannot spike vertices
                lo = max(st['min'], st['mean'] - 2.2 * max(st['std'], 1e-4))
                hi = min(st['max'], st['mean'] + 2.2 * max(st['std'], 1e-4))
                val = float(np.clip(val, lo, hi))
                dval = raw[idx] + bone_strength * (val - raw[idx])
                raw[idx] = dval
                if is_left:
                    raw[idx + 10] = dval * float(_REVERSE_10[off])
                ptr += 1

    if ptr != 205:
        raise RuntimeError(f'FDE bone decode pointer mismatch: {ptr} != 205')
    abmx = {name: raw[bi * 10:(bi + 1) * 10].copy() for bi, name in enumerate(FDE_BONES)}
    return sliders, abmx
