"""HS2 BodyLab desktop workbench: fit HS2 body proportions from photo + height (cm) while preserving head."""
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import psutil

if sys.stderr is None:
    sys.stderr = open(Path(__file__).resolve().parent / 'workspace/body_startup.log', 'a', encoding='utf8')
if sys.stdout is None:
    sys.stdout = sys.stderr

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QLockFile
from PyQt5.QtGui import QPixmap, QIcon, QImage
from PyQt5.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QLabel,
    QPushButton, QToolButton, QFileDialog, QMessageBox, QCheckBox, QComboBox,
    QSizePolicy, QScrollArea, QDoubleSpinBox, QDialog,
)
from PIL import Image
from engine.body_project import BodyProject, BODY_PROJECTS, WORK, validate_card, digest
from engine.body_fit import BODY_GROUPS
from tools.client import ready, request


def connect(project):
    if not ready():
        running = any((i.info['name'] or '').lower() == 'honeyselect2.exe' for i in psutil.process_iter(['name']))
        if not running:
            game = WORK.parent.parent / 'HoneySelect 2'
            if not (game / 'BepInEx/Plugins/HS2.FaceLab.dll').exists():
                raise RuntimeError('找不到 FaceLab 游戏插件')
            subprocess.Popen(
                [str(game / 'HoneySelect2.exe'), '-screen-fullscreen', '0', '-screen-width', '1280', '-screen-height', '720'],
                cwd=game,
            )
        project.report('正在等待 HS2 加载')
    entered = False
    for _ in range(180):
        project.check()
        if ready():
            try:
                status = (WORK / 'probe.txt').read_text().splitlines()
            except OSError:
                status = []
            if any(line.startswith('Maker ready') for line in status):
                time.sleep(0.6)
                return
            if 'title ready' in status and not entered:
                project.report('正在进入女性角色编辑器')
                request('maker')
                entered = True
        time.sleep(1)
    raise RuntimeError('未连接女性编辑器，请确认 HS2 已进入标题画面或女性编辑器')


class Worker(QThread):
    progress = pyqtSignal(str)

    def __init__(self, project, fn):
        super().__init__()
        self.project = project
        self.fn = fn
        self.error = None
        self.result = None

    def run(self):
        p = self.project
        p.report = self.progress.emit
        p.cancel = self.isInterruptionRequested
        try:
            connect(p)
            p.check()
            self.result = self.fn()
        except Exception as e:
            self.error = str(e)
            with (WORK / 'body_desktop.log').open('a', encoding='utf8') as f:
                traceback.print_exc(file=f)


class BodyReview(QDialog):
    def __init__(self, parent, p):
        super().__init__(parent)
        self.p = p
        self.setWindowTitle('BodyLab · 导出核验对比')
        layout = QVBoxLayout(self)
        self.pick = QComboBox()
        self.items = list(reversed(p.data['exports']))
        for e in self.items:
            self.pick.addItem(f"人物卡  {e['file']}   /   候选 {e['id'][:8]}")
        layout.addWidget(self.pick)
        self.pics = QHBoxLayout()
        layout.addLayout(self.pics)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addStretch()
        for text, fn in [('打开导出目录', self.directory), ('返回优选', self.accept)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.pick.currentIndexChanged.connect(self.show_item)
        if self.items:
            self.show_item(0)

    def directory(self):
        os.startfile(str(self.p.folder / 'exports'))

    def show_item(self, k):
        while self.pics.count():
            self.pics.takeAt(0).widget().deleteLater()
        e = self.items[k]
        p = self.p
        dest = p.folder / 'exports'
        card = dest / e['file']
        check = dest / (card.stem + '_reload.png')
        if digest(card) != e['hash'] or (e.get('reload_hash') and digest(check) != e['reload_hash']):
            self.note.setText('导出文件已被修改，请重新导出核对')
            return
        cols = [('目标身材照片', p.folder / 'target.png')]
        if (p.folder / 'orig_body.png').exists():
            cols.append(('原卡身材(同身高)', p.folder / 'orig_body.png'))
        cols.append(('最终卡重载实拍', check))

        avail_w = max(720, self.screen().availableGeometry().width() - 120)
        w = min(320, avail_w // len(cols))
        h = int(w * 1.45)
        for title, path in cols:
            box = QWidget()
            col = QVBoxLayout(box)
            col.setContentsMargins(6, 8, 6, 8)
            lbl = QLabel()
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFixedSize(w, h)
            lbl.setStyleSheet('background:#222831;border-radius:8px')
            lbl.setPixmap(QPixmap(str(path)).scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            col.addWidget(lbl)
            col.addWidget(QLabel(title, alignment=Qt.AlignCenter))
            self.pics.addWidget(box)

        m = e.get('measure', {})
        self.note.setText(
            f"目标身高 {p.data['target_height']:.1f} cm · 实测身高 {m.get('height_cm', -1):.2f} cm  |  "
            f"胸 {m.get('bust_cm', -1):.1f} / 腰 {m.get('waist_cm', -1):.1f} / 臀 {m.get('hip_cm', -1):.1f} cm\n"
            f"头部保留校验：{'通过（面部59项、眉眼ABMX、发型完全一致）' if e.get('head_preserved') else '未核验'}  ·  "
            f"重载像素平均差 {e['mae']:.3f} / 255"
        )


def _side_by_side_pixmap(p1, p2):
    im1 = Image.open(p1).convert('RGB')
    im2 = Image.open(p2).convert('RGB')
    w = im1.width + im2.width
    h = max(im1.height, im2.height)
    canvas = Image.new('RGB', (w, h), (34, 40, 49))
    canvas.paste(im1, (0, 0))
    canvas.paste(im2, (im1.width, 0))
    data = canvas.tobytes('raw', 'RGB')
    qimg = QImage(data, w, h, w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class BodyWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('HS2 BodyLab  ·  身形拟合工作台')
        area = self.screen().availableGeometry()
        self.resize(min(1220, area.width() - 32), min(920, area.height() - 68))
        self.p = None
        self.photo = None
        self.side_photo = None
        self.worker = None
        self.template = WORK / 'base.png'
        self.actions = []
        self.setStyleSheet("""
        QWidget{background:#15181d;color:#e3e8ed;font:14px 'Microsoft YaHei UI'}
        QLabel#title{font-size:24px;font-weight:700;color:#77e4d0}
        QLabel#muted{color:#aab4c3;font-size:13px}
        QPushButton,QToolButton,QComboBox,QDoubleSpinBox{background:#272d36;border:1px solid #343c46;border-radius:7px;padding:7px}
        QPushButton:hover,QToolButton:hover{border-color:#77e4d0}
        QToolButton{padding:4px;font-size:12px}
        QToolButton:checked{border:2px solid #73e4ce;background:#1d4745}
        QPushButton#primary{background:#73e4ce;color:#112c29;font-weight:bold}
        QPushButton:disabled,QToolButton:disabled{color:#687584;background:#20242b}
        """)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 14, 20, 14)

        top = QHBoxLayout()
        outer.addLayout(top)
        top.addWidget(QLabel('BodyLab', objectName='title'))
        self.title = QLabel('HS2   /   身形拟合 · 保留头部', objectName='muted')
        top.addWidget(self.title)
        top.addStretch()
        top.addWidget(QLabel('预览视角'))
        self.view_mode = QComboBox()
        self.view_mode.addItems(['正面', '3/4 视角', '正+侧拼图', '穿衣效果'])
        self.view_mode.currentIndexChanged.connect(self.refresh)
        top.addWidget(self.view_mode)
        self.compare = self.btn(top, '重载对比', self.review)
        self.btn(top, '打开项目', self.open)
        self.btn(top, '项目目录', self.directory)

        body = QHBoxLayout()
        outer.addLayout(body, 1)

        left = QVBoxLayout()
        panel = QWidget()
        panel.setFixedWidth(285)
        panel.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(308)
        body.addWidget(scroll)

        left.addWidget(QLabel('输入角色卡（保留面部与发型）'))
        self.tpl = self.btn(left, '角色卡  ·  base.png', self.card)

        h_row = QHBoxLayout()
        h_row.addWidget(QLabel('目标身高'))
        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(130.0, 200.0)
        self.height_spin.setSingleStep(0.5)
        self.height_spin.setDecimals(1)
        self.height_spin.setValue(165.0)
        self.height_spin.setSuffix(' cm')
        h_row.addWidget(self.height_spin, 1)
        self.actions.append(self.height_spin)
        left.addLayout(h_row)

        left.addWidget(QLabel('目标身材照片'))
        self.ref = QLabel('请选择正面全身或半身照片')
        self.ref.setAlignment(Qt.AlignCenter)
        self.ref.setFixedSize(262, 270)
        self.ref.setStyleSheet('background:#222831;border-radius:8px')
        left.addWidget(self.ref)

        p_row = QHBoxLayout()
        self.btn(p_row, '选择正面照片', self.choose)
        self.side_btn = self.btn(p_row, '侧面照(可选)', self.choose_side)
        left.addLayout(p_row)

        self.side_info = QLabel('侧面照：未选择（可选，用于胸腰臀前后厚度）', objectName='muted')
        self.side_info.setWordWrap(True)
        left.addWidget(self.side_info)

        self.show_overlay = QCheckBox('显示人体测量轮廓线')
        self.show_overlay.toggled.connect(self.refresh)
        left.addWidget(self.show_overlay)

        self.manual = QCheckBox('照片仅供对照，从原卡身材开始')
        self.actions.append(self.manual)
        left.addWidget(self.manual)

        self.clothed = QCheckBox('同时拍摄穿衣效果（较慢）')
        self.actions.append(self.clothed)
        left.addWidget(self.clothed)

        self.btn(left, '生成新项目', self.start, True)

        left.addSpacing(8)
        left.addWidget(QLabel('历史轮次'))
        self.history = QComboBox()
        self.history.activated.connect(self.jump)
        left.addWidget(self.history)
        self.actions.append(self.history)

        self.summary = QLabel('', objectName='muted')
        self.summary.setWordWrap(True)
        left.addWidget(self.summary)

        left.addWidget(QLabel('锁定区域（保持不变）'))
        groups = QGridLayout()
        left.addLayout(groups)
        self.locks = {}
        for k, name in enumerate(BODY_GROUPS):
            box = QCheckBox(name)
            if name == '头身比':
                box.setChecked(True)
            self.locks[name] = box
            groups.addWidget(box, k // 2, k % 2)
            self.actions.append(box)

        self.abmx = QCheckBox('ABMX 腿长/脊柱/肩宽比例微调')
        left.addWidget(self.abmx)
        self.actions.append(self.abmx)
        left.addStretch()

        hint = QLabel('先点最接近的一张，可多选组合。导出前会自动核验头部数据 100% 保留。', objectName='muted')
        hint.setWordWrap(True)
        left.addWidget(hint)

        self.grid = QGridLayout()
        body.addLayout(self.grid, 1)
        self.tiles = []
        for i in range(9):
            t = QToolButton()
            t.setCheckable(True)
            t.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            t.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            t.setMinimumSize(130, 165)
            t.clicked.connect(lambda _, k=i: self.toggle(k))
            self.grid.addWidget(t, i // 3, i % 3)
            self.tiles.append(t)

        bar = QHBoxLayout()
        outer.addLayout(bar)
        self.status = QLabel('生成时会自动连接 HS2 · 仅在本机处理')
        self.status.setMinimumWidth(120)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        bar.addWidget(self.status, 1)
        self.stop = QPushButton('取消')
        self.stop.clicked.connect(self.cancel)
        bar.addWidget(self.stop)
        self.back = self.btn(bar, '上一轮', self.previous)
        self.wide = self.btn(bar, '都不像', lambda: self.advance(True))
        self.next = self.btn(bar, '生成下一轮', self.advance)
        self.out = self.btn(bar, '满意并导出', self.export, True)
        self.refresh()

    def btn(self, layout, text, fn, primary=False):
        b = QPushButton(text)
        if primary:
            b.setObjectName('primary')
        b.clicked.connect(lambda: fn())
        layout.addWidget(b)
        self.actions.append(b)
        return b

    def warn(self, e):
        QMessageBox.warning(self, 'BodyLab', str(e)[:600])

    def review(self):
        try:
            BodyReview(self, self.p).exec_()
        except Exception as e:
            self.warn(e)

    def directory(self):
        BODY_PROJECTS.mkdir(exist_ok=True, parents=True)
        os.startfile(str(self.p.folder if self.p else BODY_PROJECTS))

    def choose(self):
        f, _ = QFileDialog.getOpenFileName(self, '选择正面身材照片', '', '照片 (*.png *.jpg *.jpeg *.webp *.bmp)')
        if f:
            self.p = None
            self.photo = Path(f)
            self.refresh()

    def choose_side(self):
        if self.side_photo is not None and not self.p:
            # Toggle clear if already set
            f, _ = QFileDialog.getOpenFileName(self, '选择侧面身材照片（取消则清除）', '', '照片 (*.png *.jpg *.jpeg *.webp *.bmp)')
            if not f:
                self.side_photo = None
                self.side_info.setText('侧面照：未选择（可选）')
                return
        else:
            f, _ = QFileDialog.getOpenFileName(self, '选择侧面身材照片', '', '照片 (*.png *.jpg *.jpeg *.webp *.bmp)')
        if f:
            self.p = None
            self.side_photo = Path(f)
            self.side_info.setText('侧面照：' + self.side_photo.name)

    def card(self):
        f, _ = QFileDialog.getOpenFileName(
            self, '选择 HS2 女性人物卡',
            str(WORK.parent.parent / 'HoneySelect 2/UserData/chara/female'),
            '人物卡 (*.png)',
        )
        if f:
            try:
                validate_card(f)
            except Exception:
                return self.warn('无法读取有效 HS2 女性人物卡')
            self.template = Path(f)
            self.tpl.setText('角色卡  ·  ' + self.template.stem[:14])
            self.p = None
            self.refresh()

    def open(self):
        f, _ = QFileDialog.getOpenFileName(self, '打开身材项目', str(BODY_PROJECTS), '项目 (project.json)')
        if f:
            try:
                self.attach(BodyProject(Path(f).parent))
            except Exception as e:
                self.warn(e)

    def attach(self, p):
        self.p = p
        self.photo = p.folder / 'target.png'
        self.side_photo = (p.folder / 'side_target.png') if (p.folder / 'side_target.png').exists() else None
        self.template = p.folder / 'template.png'
        self.tpl.setText('角色卡  ·  ' + p.data['template'][:10])
        self.height_spin.setValue(float(p.data['target_height']))
        self.manual.setChecked(bool(p.data.get('manual')))
        self.side_info.setText('侧面照：已载入' if self.side_photo else '侧面照：未选择（可选）')
        if p.current:
            self.options()
        self.refresh()

    def start(self):
        if not self.photo:
            return self.warn('请先选择目标身材照片')
        if not self.template.exists():
            return self.warn('请选择有效的 HS2 女性人物卡')
        try:
            project = BodyProject.create(
                self.template,
                self.photo,
                self.height_spin.value(),
                side_photo=self.side_photo,
                manual=self.manual.isChecked(),
            )
            self.attach(project)
        except Exception as e:
            return self.warn(e)
        self.advance()

    def advance(self, explore=False):
        locks = [name for name, b in self.locks.items() if b.isChecked()]
        abmx = self.abmx.isChecked()
        clothed = self.clothed.isChecked()
        self.run(lambda: self.p.advance(explore=explore, locks=locks, abmx=abmx, clothed=clothed))

    def options(self):
        r = self.p.current
        if not r:
            return
        for name, b in self.locks.items():
            b.setChecked(name in r.get('locks', []))
        self.abmx.setChecked(bool(r.get('abmx')))
        self.clothed.setChecked(bool(r.get('clothed')))

    def run(self, fn):
        if self.worker:
            return
        self.worker = Worker(self.p, fn)
        self.worker.progress.connect(self.status.setText)
        self.worker.finished.connect(self.done)
        self.refresh()
        self.worker.start()

    def done(self):
        job = self.worker
        self.worker = None
        self.p = BodyProject(job.project.folder)
        if self.p.current:
            self.options()
        self.refresh()
        if job.error:
            self.status.setText('操作未完成')
            self.warn(job.error)
        elif job.result:
            self.status.setText('已重载验证 · ' + job.result.name)
            self.review()
        else:
            self.status.setText('本轮已保存，可点选候选')

    def cancel(self):
        if self.worker:
            self.worker.requestInterruption()
            self.status.setText('正在等待安全恢复角色')

    def closeEvent(self, event):
        if self.worker:
            self.cancel()
            event.ignore()
        else:
            event.accept()

    def jump(self, k):
        self.p.data['cursor'] = k
        self.options()
        self.p.save()
        self.refresh()

    def previous(self):
        self.p.back()
        self.options()
        self.refresh()

    def export(self):
        i = self.p.current['selected'][0]
        self.run(lambda: self.p.export(i))

    def toggle(self, k):
        r = self.p.current
        ids = r['selected'].copy()
        i = r['ids'][k]
        if i in ids:
            ids.remove(i)
        else:
            ids.append(i)
        self.p.select(ids)
        self.refresh()

    def resizeEvent(self, event):
        for t in self.tiles:
            w = max(80, t.width() - 14)
            h = max(110, t.height() - 38)
            t.setIconSize(QSize(w, h))

    def refresh(self):
        idle = self.worker is None
        p = self.p
        r = p.current if p else None
        for b in self.actions:
            b.setEnabled(idle)
        self.stop.setVisible(not idle)
        self.compare.setEnabled(bool(idle and p and p.data['exports']))
        self.history.clear()
        if p:
            for k, h in enumerate(p.data['rounds']):
                self.history.addItem(f"{k + 1:02d}  第 {h['depth']} 轮 · {h['seconds']:.1f}秒")
            self.history.setCurrentIndex(p.data['cursor'])

        if self.photo:
            show_path = self.photo
            if p and self.show_overlay.isChecked() and (p.folder / 'target_overlay.png').exists():
                show_path = p.folder / 'target_overlay.png'
            ref = QPixmap(str(show_path))
            self.ref.setPixmap(ref.scaled(262, 270, Qt.KeepAspectRatio, Qt.SmoothTransformation))

        if idle and r:
            self.status.setText('已载入项目 · ' + p.folder.name)
        self.title.setText(f"第 {r['depth']} 轮   /   已选 {len(r['selected'])}" if r else 'HS2   /   身形拟合 · 保留头部')

        if p and r:
            mode_txt = '人工对照' if p.data['manual'] else ('校准闭环拟合' if p.data.get('calibrated') else '基础拟合')
            sel_id = r['selected'][0] if r['selected'] else r['ids'][0]
            m = p.item(sel_id).get('measure', {})
            self.summary.setText(
                f"{mode_txt} · 目标 {p.data['target_height']:.1f} cm\n"
                f"当前参考：高 {m.get('height_cm', -1):.1f} / 胸 {m.get('bust_cm', -1):.1f} / "
                f"腰 {m.get('waist_cm', -1):.1f} / 臀 {m.get('hip_cm', -1):.1f} cm"
            )
        else:
            self.summary.setText('')

        vidx = self.view_mode.currentIndex()
        for k, t in enumerate(self.tiles):
            t.setEnabled(bool(idle and r))
            if not r:
                t.setIcon(QIcon())
                t.setText(f'{k + 1:02d}')
                t.setChecked(False)
                continue
            i = r['ids'][k]
            c = p.item(i)
            if vidx == 1:
                pix = QPixmap(str(p.preview(i, '3q')))
            elif vidx == 2 and c.get('hash_side'):
                pix = _side_by_side_pixmap(p.preview(i, 'front'), p.preview(i, 'side'))
            elif vidx == 3 and c.get('hash_clothed'):
                pix = QPixmap(str(p.preview(i, 'clothed')))
            else:
                pix = QPixmap(str(p.preview(i, 'front')))
            t.setIcon(QIcon(pix))
            t.setChecked(i in r['selected'])
            tag = '首选' if (r['selected'] and r['selected'][0] == i) else ('已选' if t.isChecked() else c['label'])
            t.setText(f"{k + 1:02d}  {'✓ ' + c['label'] if tag == '首选' else tag}")
            m = c.get('measure', {})
            err_txt = f" · 误差 {c['error']:.3f}" if c.get('error') is not None else ''
            t.setToolTip(
                f"{c['label']} · {i}{err_txt}\n"
                f"高 {m.get('height_cm', -1):.1f} cm · 胸 {m.get('bust_cm', -1):.1f} · "
                f"腰 {m.get('waist_cm', -1):.1f} · 臀 {m.get('hip_cm', -1):.1f} cm"
            )

        for b in self.locks.values():
            b.setEnabled(bool(idle))
        self.back.setEnabled(bool(idle and r and r['previous'] >= 0))
        self.wide.setEnabled(bool(idle and r))
        self.next.setEnabled(bool(idle and r and r['selected']))
        self.out.setEnabled(bool(idle and r and len(r['selected']) == 1))


if __name__ == '__main__':
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app = QApplication(sys.argv)
    lock = QLockFile(str(WORK / 'body_desktop.lock'))
    if not lock.tryLock(50):
        sys.exit('BodyLab 已打开')
    window = BodyWindow()
    if len(sys.argv) > 1:
        window.attach(BodyProject(Path(sys.argv[1])))
    window.show()
    sys.exit(app.exec_())
