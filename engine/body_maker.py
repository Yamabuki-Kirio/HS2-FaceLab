"""Serial transactions with the HS2 Maker plugin for body fitting."""
import contextlib
import time
import uuid
import numpy as np
from tools.client import WORK, request
from . import maker


def _parse(text, n, label):
    arr = np.fromstring(text, dtype=np.float32, sep=',')
    if arr.shape != (n,) or not np.isfinite(arr).all():
        raise ValueError(f'{label}读取异常: {text[:120]}')
    return arr


def body_read():
    return _parse(request('bodyread'), 33, '身材滑块')


def body_apply(b):
    arr = np.asarray(b, dtype=np.float32)
    y = _parse(request('bodyapply', ','.join(map(str, arr))), 33, '身材滑块')
    if not np.allclose(y, arr, atol=1e-6, rtol=0):
        raise RuntimeError('身材滑块写入不一致')
    return y


def body_abmx(values=None):
    args = [] if values is None else [','.join(map(str, np.asarray(values, dtype=np.float32)))]
    x = _parse(request('bodyabmx', *args), 5, '身材 ABMX')
    if values is not None and not np.allclose(x, values, atol=1e-6, rtol=0):
        raise ValueError('身材 ABMX 写入失败')
    return x


def body_clothes(hide=True):
    return request('bodyclothes', 'hide' if hide else 'restore')


def body_measure():
    out = {}
    for part in request('bodymeasure').split():
        k, v = part.split('=')
        out[k] = float(v)
    return out


def body_capture(name, yaw=0.0, fov=22.0, w=512, h=768):
    request('bodycapture', name, yaw, fov, w, h)
    return WORK / (name + '.png')


def body_render(name, b, abmx=None, yaw=0.0, delay=0.25, w=512, h=768):
    if abmx is not None:
        body_abmx(abmx)
    body_apply(b)
    time.sleep(delay)
    return body_capture(name, yaw=yaw, w=w, h=h)


def solve_height(target_cm, b_init, abmx=None, tol=0.15):
    b = np.asarray(b_init, dtype=np.float32).copy()
    if abmx is not None:
        body_abmx(abmx)

    def meas(val):
        b[0] = float(val)
        body_apply(b)
        time.sleep(0.16)
        return body_measure()

    x0 = float(b[0])
    m0 = meas(x0)
    h0 = m0['height_cm']
    if h0 < 0 or abs(h0 - target_cm) <= tol:
        return b, m0

    x1 = float(np.clip(x0 + (target_cm - h0) * 0.04, -0.8, 1.8))
    m1 = meas(x1)
    h1 = m1['height_cm']
    for _ in range(5):
        if abs(h1 - target_cm) <= tol:
            break
        slope = (h1 - h0) / (x1 - x0) if abs(x1 - x0) > 1e-5 else 25.0
        if abs(slope) < 1e-3:
            slope = 25.0
        x2 = float(np.clip(x1 + (target_cm - h1) / slope, -0.8, 1.8))
        if abs(x2 - x1) < 1e-5:
            break
        x0, h0 = x1, h1
        x1 = x2
        m1 = meas(x1)
        h1 = m1['height_cm']
    return b, m1


@contextlib.contextmanager
def body_session(template, hide_clothes=True):
    token = 'backup_' + uuid.uuid4().hex[:12]
    old_face = maker.parse(request('read'))
    old_extra = maker.extras()
    old_body = body_read()
    old_abmx = body_abmx()
    maker.capture(token + '_preview')
    request('save', token, token + '_preview')
    try:
        face0 = maker.load(template)
        extra0 = maker.extras()
        body0 = body_read()
        abmx0 = body_abmx()
        if hide_clothes:
            body_clothes(True)
            time.sleep(0.35)
        yield face0, extra0, body0, abmx0
    finally:
        request('pose', 'release')
        request('load', token)
        time.sleep(1.5)
        if (
            not np.allclose(old_face, maker.parse(request('read')), atol=1e-5)
            or not np.allclose(old_extra, maker.extras(), atol=1e-5)
            or not np.allclose(old_body, body_read(), atol=1e-5)
            or not np.allclose(old_abmx, body_abmx(), atol=1e-5)
        ):
            raise RuntimeError('角色恢复核验失败，备份 ' + token)
