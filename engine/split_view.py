"""Interactive 1:1 IPD-aligned half-face & curtain-wipe comparison widgets for FaceLab."""
import functools
from pathlib import Path
import cv2
import numpy as np
from PyQt5.QtCore import Qt, QRect
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
from PyQt5.QtWidgets import QToolButton, QLabel
from .vision import detectors, image


@functools.lru_cache(maxsize=64)
def _aligned_rgb(path_str, mtime_ns, size, zoom_mode):
    rgb = image(Path(path_str))
    res = detectors()[1].process(rgb).multi_face_landmarks or []
    if len(res) != 1:
        h, w = rgb.shape[:2]
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = cv2.resize(rgb[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(crop)
    lm = res[0].landmark
    pts = np.array([(q.x * rgb.shape[1], q.y * rgb.shape[0]) for q in lm], dtype=np.float32)
    src = np.array([pts[468], pts[473]], dtype=np.float32)
    s = size / 512.0
    if zoom_mode in (True, 'eyes', '眼部'):
        dst = np.array([[166.0 * s, 275.0 * s], [346.0 * s, 275.0 * s]], dtype=np.float32)
    elif zoom_mode in ('nose_mouth', '鼻唇'):
        dst = np.array([[176.0 * s, 108.0 * s], [336.0 * s, 108.0 * s]], dtype=np.float32)
    else:
        dst = np.array([[196.0 * s, 230.0 * s], [316.0 * s, 230.0 * s]], dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, dst)
    if M is None:
        return np.ascontiguousarray(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA))
    out = cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(33, 38, 46))
    return np.ascontiguousarray(out)


def aligned_pixmap(path, size=512, zoom_eyes=False):
    p = Path(path)
    if not p.exists():
        return None
    mode = zoom_eyes if isinstance(zoom_eyes, str) else bool(zoom_eyes)
    arr = _aligned_rgb(str(p.resolve()), p.stat().st_mtime_ns, int(size), mode)
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, w * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _square_rect(rect):
    side = min(rect.width(), rect.height())
    return QRect(
        rect.x() + (rect.width() - side) // 2,
        rect.y() + (rect.height() - side) // 2,
        side,
        side,
    )


def paint_split(painter, rect, target_pix, cand_pix, ratio=0.5):
    sq = _square_rect(rect)
    if sq.width() < 24:
        return
    t_scaled = target_pix.scaled(sq.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    c_scaled = cand_pix.scaled(sq.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    sx = int(round(sq.width() * max(0.06, min(0.94, float(ratio)))))

    painter.save()
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.fillRect(sq, QColor('#1d222a'))
    painter.drawPixmap(sq.x(), sq.y(), t_scaled, 0, 0, sx, sq.height())
    painter.drawPixmap(sq.x() + sx, sq.y(), c_scaled, sx, 0, sq.width() - sx, sq.height())

    # Crisp divider curtain line
    painter.setPen(QPen(QColor('#73e4ce'), 2))
    painter.drawLine(sq.x() + sx, sq.y(), sq.x() + sx, sq.y() + sq.height())

    # Tiny unobtrusive corner tags
    f = QFont('Microsoft YaHei UI', 9)
    f.setBold(True)
    painter.setFont(f)
    for txt, tx in (('原图', sq.x() + 6), ('模型', sq.x() + sq.width() - 36)):
        bg = QRect(tx - 2, sq.y() + 5, 32, 16)
        painter.fillRect(bg, QColor(15, 20, 26, 175))
        painter.setPen(QColor('#e3e8ed'))
        painter.drawText(bg, Qt.AlignCenter, txt)
    painter.restore()


class SplitTile(QToolButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setMouseTracking(True)
        self._target_pix = None
        self._cand_pix = None
        self._split_enabled = True
        self._hovering = False
        self._ratio = 0.50
        self._enter_x = None
        self._moved_slide = False

    def set_split_pixmaps(self, target_pix, cand_pix, enabled=True):
        self._target_pix = target_pix
        self._cand_pix = cand_pix
        self._split_enabled = bool(enabled)
        self.update()

    def simulate_hover(self, ratio=0.50):
        if ratio is None:
            self._hovering = False
            self._moved_slide = False
        else:
            self._hovering = True
            self._ratio = float(ratio)
        self.update()

    def _icon_rect(self):
        sz = self.iconSize()
        pad_top = 6
        w = max(40, min(self.width() - 12, sz.width()))
        h = max(40, min(self.height() - 34, sz.height()))
        side = min(w, h)
        x = (self.width() - side) // 2
        y = max(4, (self.height() - 28 - side) // 2)
        return QRect(x, min(y, pad_top + 10), side, side)

    def enterEvent(self, event):
        self._hovering = True
        self._ratio = 0.50
        self._enter_x = event.pos().x()
        self._moved_slide = False
        self.update()
        super().enterEvent(event)

    def mouseMoveEvent(self, event):
        if self._hovering and self._split_enabled and self._target_pix and self._cand_pix:
            if self._enter_x is None:
                self._enter_x = event.pos().x()
            if abs(event.pos().x() - self._enter_x) > 8:
                self._moved_slide = True
            if self._moved_slide:
                r = self._icon_rect()
                self._ratio = max(0.06, min(0.94, (event.pos().x() - r.x()) / max(1, r.width())))
                self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self._hovering = False
        self._enter_x = None
        self._moved_slide = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._hovering and self._split_enabled and self._target_pix and self._cand_pix:
            p = QPainter(self)
            paint_split(p, self._icon_rect(), self._target_pix, self._cand_pix, self._ratio)


class SplitLabel(QLabel):
    def __init__(self, target_pix=None, cand_pix=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setMouseTracking(True)
        self._target_pix = target_pix
        self._cand_pix = cand_pix
        self._hovering = False
        self._ratio = 0.50
        self._enter_x = None
        self._moved_slide = False

    def simulate_hover(self, ratio=0.50):
        if ratio is None:
            self._hovering = False
        else:
            self._hovering = True
            self._ratio = float(ratio)
        self.update()

    def enterEvent(self, event):
        self._hovering = True
        self._ratio = 0.50
        self._enter_x = event.pos().x()
        self._moved_slide = False
        self.update()
        super().enterEvent(event)

    def mouseMoveEvent(self, event):
        if self._hovering and self._target_pix and self._cand_pix:
            if self._enter_x is None:
                self._enter_x = event.pos().x()
            if abs(event.pos().x() - self._enter_x) > 8:
                self._moved_slide = True
            if self._moved_slide:
                sq = _square_rect(self.rect())
                self._ratio = max(0.06, min(0.94, (event.pos().x() - sq.x()) / max(1, sq.width())))
                self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self._hovering = False
        self._enter_x = None
        self._moved_slide = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._hovering and self._target_pix and self._cand_pix:
            p = QPainter(self)
            paint_split(p, self.rect(), self._target_pix, self._cand_pix, self._ratio)
