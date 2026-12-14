import sys,os,time,traceback
from pathlib import Path
if sys.stderr is None:sys.stderr=open(Path(__file__).resolve().parent/"workspace/startup.log","a",encoding="utf8")
if sys.stdout is None:sys.stdout=sys.stderr
from PyQt5.QtCore import Qt,QThread,pyqtSignal,QSize,QLockFile
from PyQt5.QtGui import QPixmap,QIcon
from PyQt5.QtWidgets import (QApplication,QWidget,QHBoxLayout,QVBoxLayout,QGridLayout,QLabel,
    QPushButton,QToolButton,QFileDialog,QMessageBox,QCheckBox,QComboBox,QSizePolicy,QSlider,QInputDialog)
from engine.project import Project,WORK,PROJECTS,validate,memory
from engine.maker import request
from engine.regions import GROUPS
from engine.split_view import SplitTile,aligned_pixmap
from review import Review
from PyQt5.QtWidgets import QScrollArea
from tools.client import ready
import subprocess,psutil

def connect(project):
    if not ready():
        running=any((i.info['name'] or '').lower()=='honeyselect2.exe' for i in psutil.process_iter(['name']))
        if not running:
            game=WORK.parent.parent/'HoneySelect 2'
            if not (game/'BepInEx/Plugins/HS2.FaceLab.dll').exists():raise RuntimeError('找不到 FaceLab 游戏插件')
            subprocess.Popen([str(game/'HoneySelect2.exe'),'-screen-fullscreen','0','-screen-width','1280','-screen-height','720'],cwd=game)
        project.report('正在等待 HS2 加载')
    entered=False
    for _ in range(180):
        project.check()
        if ready():
            try:status=(WORK/'probe.txt').read_text().splitlines()
            except OSError:status=[]
            if any(line.startswith('Maker ready') for line in status):
                time.sleep(.6)
                return
            if 'title ready' in status and not entered:
                project.report('正在进入女性角色编辑器')
                request('maker')
                entered=True
        time.sleep(1)
    raise RuntimeError('未连接女性编辑器，请确认 HS2 已进入标题画面或女性编辑器')

DETAILS=('眉眼联调','眼睑','虹膜','眉毛','眼睛')

class Worker(QThread):
    progress=pyqtSignal(str)
    def __init__(self,project,fn):
        super().__init__()
        self.project=project
        self.fn=fn
        self.error=None
        self.result=None
    def run(self):
        p=self.project
        p.report=self.progress.emit
        p.cancel=self.isInterruptionRequested
        try:
            connect(p)
            p.check()
            self.result=self.fn()
        except Exception as e:
            self.error=str(e)
            with (WORK/'desktop.log').open('a',encoding='utf8') as f:traceback.print_exc(file=f)

class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('HS2 FaceLab  ·  人像工作台')
        area=self.screen().availableGeometry()
        self.resize(min(1160,area.width()-32),min(900,area.height()-68))
        self.p=self.photo=self.worker=None
        self.template=(WORK/'head1_base.png') if (WORK/'head1_base.png').exists() else ((WORK/'head2_base.png') if (WORK/'head2_base.png').exists() else (WORK/'base.png'))
        self.actions=[]
        self.setStyleSheet("""
        QWidget{background:#15181d;color:#e3e8ed;font:14px 'Microsoft YaHei UI'}
        QLabel#title{font-size:24px;font-weight:700;color:#77e4d0}
        QLabel#muted{color:#aab4c3;font-size:13px}
        QPushButton,QToolButton,QComboBox{background:#272d36;border:1px solid #343c46;border-radius:7px;padding:8px}
        QPushButton:hover,QToolButton:hover{border-color:#77e4d0}
        QToolButton{padding:3px;font-size:13px}
        QToolButton:checked{border:2px solid #73e4ce;background:#1d4745}
        QPushButton#primary{background:#73e4ce;color:#112c29;font-weight:bold}
        QPushButton:disabled,QToolButton:disabled{color:#687584;background:#20242b}
        """)
        outer=QVBoxLayout(self)
        outer.setContentsMargins(22,16,22,16)
        top=QHBoxLayout()
        outer.addLayout(top)
        top.addWidget(QLabel('FaceLab',objectName='title'))
        self.title=QLabel('HS2   /   正脸优选',objectName='muted')
        top.addWidget(self.title)
        top.addStretch()
        self.zoom=QCheckBox('放大眼部')
        self.zoom.toggled.connect(self._on_zoom_chk)
        top.addWidget(self.zoom)
        self.zoomRegion=QComboBox()
        self.zoomRegion.addItems(['全脸','眼部','鼻唇'])
        self.zoomRegion.currentIndexChanged.connect(self._on_zoom_region)
        top.addWidget(self.zoomRegion)
        self.angleBox=QComboBox()
        self.angleBox.addItems(['0° 正脸','+25° 右侧','-25° 左侧','+58° 大侧'])
        self.angleBox.currentIndexChanged.connect(self.refresh)
        top.addWidget(self.angleBox)
        self.angleBtn=self.btn(top,'多角度预拍',self.capture_angles)
        self.hoverSplit=QCheckBox('悬停半脸对比')
        self.hoverSplit.setChecked(True)
        self.hoverSplit.setToolTip('鼠标悬停到候选格上时，显示 1:1 瞳距对齐的左照片/右模型对比（左右滑动控制分界线）')
        self.hoverSplit.toggled.connect(self.refresh)
        top.addWidget(self.hoverSplit)
        self.compare=self.btn(top,'重载对比',self.review)
        self.fde=self.btn(top,'添加 FDE 对照卡',self.add_reference)
        self.btn(top,'打开项目',self.open)
        self.btn(top,'项目目录',self.directory)
        body=QHBoxLayout()
        outer.addLayout(body,1)
        left=QVBoxLayout()
        panel=QWidget()
        panel.setFixedWidth(275)
        panel.setLayout(left)
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(298)
        body.addWidget(scroll)
        left.addWidget(QLabel('参考照片'))
        self.ref=QLabel('选择单人正面照')
        self.ref.setAlignment(Qt.AlignCenter)
        self.ref.setFixedSize(255,255)
        self.ref.setStyleSheet('background:#222831;border-radius:8px')
        left.addWidget(self.ref)
        self.btn(left,'选择照片',self.choose)
        self.tpl=self.btn(left,'模板  ·  写实头模 Head1' if self.template.name=='head1_base.png' else ('模板  ·  写实头模 Head2' if self.template.name=='head2_base.png' else '模板  ·  官方示例 02'),self.card)
        self.manual=QCheckBox('照片仅供对照，从模板开始')
        left.addWidget(self.manual)
        self.actions.append(self.manual)
        self.brown=QCheckBox('深棕虹膜 · 照片拟合前底色')
        self.brown.setToolTip('只修改本次项目副本。保留原卡和服装。')
        self.actions.append(self.brown)
        left.addWidget(self.brown)
        self.btn(left,'生成新项目',self.start,True)
        self.v3AutoBtn=self.btn(left,'一键 V3 全自动',self.v3_auto,True)
        left.addSpacing(8)
        left.addWidget(QLabel('V3 专项与阶段控制'))
        v3g=QGridLayout()
        left.addLayout(v3g)
        self.v3EyeBtn=self.btn_grid(v3g,'眼神专调',self.v3_eyes,0,0)
        self.v3HairBtn=self.btn_grid(v3g,'头型发型',self.v3_hair,0,1)
        self.v3BrowBtn=self.btn_grid(v3g,'眉毛专调',self.v3_brows,1,0)
        self.v3OverlayBtn=self.btn_grid(v3g,'分区贴图',self.v3_overlay,1,1)
        tg=QGridLayout()
        left.addLayout(tg)
        self.v3Toggles={}
        for k,(key,lbl,default_on) in enumerate([
            ('bones_locked','锁定骨相',True),
            ('eyes','眼神',True),
            ('hair','发型',True),
            ('brows','眉毛',True),
            ('overlay','分区贴图',True),
        ]):
            cb=QCheckBox(lbl)
            cb.setChecked(default_on)
            cb.toggled.connect(self._save_v3_ui_opts)
            self.v3Toggles[key]=cb
            tg.addWidget(cb,k//3,k%3)
            self.actions.append(cb)
        self.v3RollbackBtn=self.btn(left,'回退 V3 阶段',self.v3_rollback)
        left.addWidget(QLabel('分区贴图强度 (皮肤/眼周/唇/去阴影)'))
        self.ovSliders={}
        for key,lbl,val in [('skin','皮肤',80),('eye','眼周',88),('lip','唇部',80),('shadow_lift','去阴影',14)]:
            row=QHBoxLayout()
            row.addWidget(QLabel(lbl))
            sl=QSlider(Qt.Horizontal)
            sl.setRange(0,100)
            sl.setValue(val)
            sl.sliderReleased.connect(self._save_v3_ui_opts)
            row.addWidget(sl,1)
            left.addLayout(row)
            self.ovSliders[key]=sl
            self.actions.append(sl)
        self.bodyMergeBtn=self.btn(left,'身材融合导出 (BodyLab)',self.merge_body_dialog)
        left.addSpacing(8)
        left.addWidget(QLabel('历史轮次'))
        self.history=QComboBox()
        self.history.activated.connect(self.jump)
        left.addWidget(self.history)
        self.actions.append(self.history)
        self.summary=QLabel('',objectName='muted')
        self.summary.setWordWrap(True)
        left.addWidget(self.summary)
        left.addWidget(QLabel('下一轮锁定首选五官'))
        groups=QGridLayout()
        left.addLayout(groups)
        self.locks={}
        for k,name in enumerate(GROUPS):
            box=QCheckBox(name)
            self.locks[name]=box
            groups.addWidget(box,k//3,k%3)
            self.actions.append(box)
        self.abmx=QCheckBox('ABMX 骨骼微调')
        left.addWidget(self.abmx)
        self.actions.append(self.abmx)
        left.addStretch()
        hint=QLabel('先选最像的一张，再点其他候选进行组合。导出时仅保留一个选中项。',objectName='muted')
        hint.setWordWrap(True)
        left.addWidget(hint)
        self.grid=QGridLayout()
        body.addLayout(self.grid,1)
        self.tiles=[]
        for i in range(9):
            t=SplitTile()
            t.setCheckable(True)
            t.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            t.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
            t.setMinimumSize(130,125)
            t.clicked.connect(lambda _,k=i:self.toggle(k))
            self.grid.addWidget(t,i//3,i%3)
            self.tiles.append(t)
        bar=QHBoxLayout()
        outer.addLayout(bar)
        self.status=QLabel('生成时会自动连接 HS2 · 仅在本机处理')
        self.status.setMinimumWidth(100)
        self.status.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        bar.addWidget(self.status,1)
        self.stop=QPushButton('取消')
        self.stop.clicked.connect(self.cancel)
        bar.addWidget(self.stop)
        self.back=self.btn(bar,'上一轮',self.previous)
        self.part=QComboBox()
        self.part.addItems([*DETAILS,'鼻子','嘴唇'])
        bar.addWidget(self.part)
        self.focusBtn=self.btn(bar,'只调此处',self.only)
        self.focusBtn.setToolTip('单选一张作为起点，只改变下拉框里的部位，其余参数完全保留')
        self.wide=self.btn(bar,'都不像',lambda:self.advance(True))
        self.makeupBtn=self.btn(bar,'妆容优选',self.makeup)
        self.makeupBtn.setToolTip('锁定骨相，从本机写实素材白名单中组合眉/睫毛/瞳孔/唇色')
        self.deepBtn=self.btn(bar,'深度精修',self.deep_refine)
        self.deepBtn.setToolTip('运行 42 滑块 + 8 骨骼 + 写实素材 ArcFace/SFace 深度精修（纯 3D 提似度）')
        self.overlayBtn=self.btn(bar,'贴图融合',self.overlay)
        self.overlayBtn.setToolTip('锁定骨相与妆容，闭环去高光烘培自适应 UV 人脸贴图多档融合度')
        self.next=self.btn(bar,'生成下一轮',self.advance)
        self.out=self.btn(bar,'满意并导出',self.export,True)
        self.refresh()
    def btn(self,layout,text,fn,primary=False):
        b=QPushButton(text)
        if primary:b.setObjectName('primary')
        b.clicked.connect(lambda:fn())
        layout.addWidget(b)
        self.actions.append(b)
        return b
    def btn_grid(self,grid,text,fn,row,col):
        b=QPushButton(text)
        b.clicked.connect(lambda:fn())
        grid.addWidget(b,row,col)
        self.actions.append(b)
        return b
    def _on_zoom_chk(self,checked):
        self.zoomRegion.blockSignals(True)
        if checked and self.zoomRegion.currentText()=='全脸':
            self.zoomRegion.setCurrentText('眼部')
        elif not checked and self.zoomRegion.currentText()!='全脸':
            self.zoomRegion.setCurrentText('全脸')
        self.zoomRegion.blockSignals(False)
        self.refresh()
    def _on_zoom_region(self):
        txt=self.zoomRegion.currentText()
        self.zoom.blockSignals(True)
        self.zoom.setChecked(txt!='全脸')
        self.zoom.blockSignals(False)
        self.refresh()
    def _v3_toggles_dict(self):
        return {k:cb.isChecked() for k,cb in self.v3Toggles.items()}
    def _v3_weights_dict(self):
        return {k:round(sl.value()/100.0,2) for k,sl in self.ovSliders.items()}
    def _save_v3_ui_opts(self):
        if self.p and (self.p.folder/'v3_state.json').exists():
            self.p.set_v3_toggles(self._v3_toggles_dict())
            self.p.set_v3_weights(self._v3_weights_dict())
    def _sync_v3_controls(self):
        if not self.p:return
        st=self.p.v3_state()
        for k,cb in self.v3Toggles.items():
            cb.blockSignals(True)
            cb.setChecked(bool(st['toggles'].get(k,True)))
            cb.blockSignals(False)
        for k,sl in self.ovSliders.items():
            sl.blockSignals(True)
            sl.setValue(int(round(float(st['weights'].get(k,0.6))*100)))
            sl.blockSignals(False)
    def warn(self,e):
        QMessageBox.warning(self,'FaceLab',str(e)[:500])
    def review(self):
        try:Review(self,self.p).exec_()
        except Exception as e:self.warn(e)
    def add_reference(self):
        f,_=QFileDialog.getOpenFileName(self,'同一张照片生成的 FDE 女性卡','','人物卡 (*.png)')
        if f:self.run(lambda:self.p.reference(f))
    def directory(self):
        PROJECTS.mkdir(exist_ok=True,parents=True)
        os.startfile(str(self.p.folder if self.p else PROJECTS))
    def choose(self):
        f,_=QFileDialog.getOpenFileName(self,'选择参考照片','','照片 (*.png *.jpg *.jpeg *.webp *.bmp)')
        if f:
            self.p=None
            self.photo=Path(f)
            self.refresh()
    def card(self):
        f,_=QFileDialog.getOpenFileName(self,'选择女性模板卡',str(WORK.parent.parent/'HoneySelect 2/UserData/chara/female'),'人物卡 (*.png)')
        if f:
            try:validate(f)
            except Exception:return self.warn('无法读取女性人物卡')
            self.template=Path(f)
            self.tpl.setText('模板  ·  '+self.template.stem[:13])
            self.p=None
            self.refresh()
    def open(self):
        f,_=QFileDialog.getOpenFileName(self,'打开项目',str(PROJECTS),'项目 (project.json)')
        if f:
            try:self.attach(Project(Path(f).parent))
            except Exception as e:self.warn(e)
    def attach(self,p):
        self.p=p
        self.photo=p.folder/'target.png'
        self.template=p.folder/'template.png'
        self.tpl.setText('模板  ·  '+p.data['template'][:10])
        self.zoom.setChecked(bool(p.current and p.current.get('focus') in DETAILS))
        self.manual.setChecked(p.data['manual'])
        self.brown.setChecked(bool(p.data.get('eye_template') or p.data.get('brown')))
        try:
            WORK.mkdir(parents=True,exist_ok=True)
            (WORK/'last_project.txt').write_text(str(p.folder),encoding='utf8')
        except OSError:pass
        self._sync_v3_controls()
        if p.current:self.options()
        self.refresh()
    def start(self):
        if not self.photo:return self.warn('请先选择照片')
        try:
            project=Project.create(self.photo,self.template,self.manual.isChecked())
            if self.brown.isChecked() and project.data.get('head_id') not in (1,2):
                from engine.eyes import iris_copy
                from engine.project import digest
                dst=project.folder/'brown.png'
                iris_copy(project.folder/'template.png',dst,[.15,.109,.094],.665,.474)
                dst.replace(project.folder/'template.png')
                project.data.update(profile_source=project.data['template'],template=digest(project.folder/'template.png'),brown=True)
                project.save()
            self.attach(project)
        except Exception as e:return self.warn(e)
        self.advance()
    def makeup(self):
        self.run(lambda:self.p.advance_makeup())
    def deep_refine(self):
        self.run(lambda:self.p.advance_deep_refine())
    def overlay(self):
        self.run(lambda:self.p.advance_overlay())
    def v3_auto(self):
        if not self.p:
            if not self.photo:return self.warn('请先选择照片')
            try:self.attach(Project.create(self.photo,self.template,self.manual.isChecked()))
            except Exception as e:return self.warn(e)
        self.run(lambda:self.p.run_v3_auto(toggles=self._v3_toggles_dict(),weights=self._v3_weights_dict()) and None)
    def v3_eyes(self):
        self.run(lambda:self.p.advance_v3_eyes(freeze_bones=self.v3Toggles['bones_locked'].isChecked()) and None)
    def v3_hair(self):
        self.run(lambda:self.p.advance_v3_hair() and None)
    def v3_brows(self):
        self.run(lambda:self.p.advance_v3_brows() and None)
    def v3_overlay(self):
        self.run(lambda:self.p.advance_v3_regional_overlay(weights=self._v3_weights_dict()) and None)
    def v3_rollback(self):
        if not self.p:return
        self.p.rollback_v3_stage()
        self._sync_v3_controls()
        self.refresh()
    def capture_angles(self):
        if not self.p or not self.p.current or not self.p.current.get('selected'):return
        cid=self.p.current['selected'][0]
        self.run(lambda:self.p.capture_multi_angles(cid) and None)
    def merge_body_dialog(self,body_photo=None,height_cm=None,side_photo=None):
        if not self.p or not self.p.current or not self.p.current.get('selected'):
            return self.warn('请先在网格中单选一张 V3 人脸候选')
        cid=self.p.current['selected'][0]
        if body_photo is None:
            f,_=QFileDialog.getOpenFileName(self,'选择正面身材照片','','照片 (*.png *.jpg *.jpeg *.webp *.bmp)')
            if not f:return
            body_photo=f
        if height_cm is None:
            h,ok=QInputDialog.getDouble(self,'目标身高','请输入真实身高（厘米）：',165.0,120.0,220.0,1)
            if not ok:return
            height_cm=h
        self.run(lambda:self.p.merge_body(cid,body_photo,float(height_cm),side_photo=side_photo)[0])
    def only(self):
        part=self.part.currentText()
        self.zoom.setChecked(part in DETAILS)
        self.run(lambda:self.p.focus(part))
    def advance(self,explore=False):
        locks=[name for name,b in self.locks.items() if b.isChecked()] if self.p.current else []
        abmx=self.abmx.isChecked()
        self.run(lambda:self.p.advance(explore,locks,abmx))
    def options(self):
        r=self.p.current
        if r and r.get('focus') in DETAILS:self.part.setCurrentText(r['focus'])
        for name,b in self.locks.items():b.setChecked(bool(r and name in r.get('locks',[])))
        self.abmx.setChecked(bool(r and r.get('abmx')))
    def run(self,fn):
        if self.worker:return
        self.worker=Worker(self.p,fn)
        self.worker.progress.connect(self.status.setText)
        self.worker.finished.connect(self.done)
        self.refresh()
        self.worker.start()
    def done(self):
        job=self.worker
        self.worker=None
        self.p=Project(job.project.folder)
        if self.p.current:self.options()
        self.refresh()
        if job.error:
            self.status.setText('操作未完成')
            self.warn(job.error)
        elif job.result=='reference':
            self.status.setText('FDE 卡已按统一机位重拍')
            if self.p.data['exports']:self.review()
        elif job.result:
            self.status.setText('已重载验证 · '+job.result.name)
            self.review()
        else:self.status.setText('本轮已保存，可点选候选')
    def cancel(self):
        if self.worker:
            self.worker.requestInterruption()
            self.status.setText('正在等待安全恢复角色')
    def closeEvent(self,event):
        if self.worker:
            self.cancel()
            event.ignore()
        else:event.accept()
    def jump(self,k):
        self.p.data['cursor']=k
        self.zoom.setChecked(self.p.current.get('focus') in DETAILS)
        self.options()
        self.p.save()
        self.refresh()
    def previous(self):
        self.p.back()
        self.zoom.setChecked(self.p.current.get("focus") in DETAILS)
        self.options()
        self.refresh()
    def export(self):
        i=self.p.current['selected'][0]
        self.run(lambda:self.p.export(i))
    def toggle(self,k):
        r=self.p.current
        if not r or k>=len(r['ids']):return
        ids=r['selected'].copy()
        i=r['ids'][k]
        if i in ids:ids.remove(i)
        else:ids.append(i)
        self.p.select(ids)
        self.refresh()
    def resizeEvent(self,event):
        for t in self.tiles:
            side=max(100,min(t.width()-14,t.height()-38))
            t.setIconSize(QSize(side,side))
    def refresh(self):
        idle=self.worker is None
        p=self.p
        r=p.current if p else None
        for b in self.actions:b.setEnabled(idle)
        self.stop.setVisible(not idle)
        self.compare.setEnabled(bool(idle and p and p.data['exports']))
        self.fde.setEnabled(bool(idle and r))
        self.history.clear()
        if p:
            for k,h in enumerate(p.data['rounds']):
                self.history.addItem('%02d   第 %d 轮 · %s · %.1f 秒'%(k+1,h['depth'],h.get('focus','全脸'),h['seconds']))
            self.history.setCurrentIndex(p.data['cursor'])
        zoom_mode=self.zoomRegion.currentText()
        angle_lbl=self.angleBox.currentText()
        if self.photo:
            ref=QPixmap(str(self.photo))
            if zoom_mode!='全脸' and p:
                try:
                    from engine.vision import detectors,image
                    rgb=image(self.photo)
                    lm=detectors()[1].process(rgb).multi_face_landmarks[0].landmark
                    l,h=ref.width(),ref.height()
                    if zoom_mode=='鼻唇':
                        cx=lm[2].x*l
                        cy=(lm[2].y+lm[17].y)*h*0.5
                        span=(lm[473].x-lm[468].x)*l
                        ref=ref.copy(int(cx-span*1.25),int(cy-span*1.15),int(span*2.5),int(span*2.3))
                    else:
                        if not hasattr(p,'eye_rect'):
                            cx=(lm[468].x+lm[473].x)*l/2
                            cy=(lm[468].y+lm[473].y)*h/2
                            span=(lm[473].x-lm[468].x)*l
                            p.eye_rect=(int(cx-span*1.15),int(cy-span*.9),int(span*2.3),int(span*1.9))
                        ref=ref.copy(*p.eye_rect)
                except (ValueError,TypeError,IndexError):pass
            self.ref.setPixmap(ref.scaled(255,255,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        if idle and r:self.status.setText('已载入项目 · '+p.folder.name)
        self.title.setText(('第 %d 轮   /   已选 %d'%(r['depth'],len(r['selected']))) if r else 'HS2   /   正脸优选')
        vram=memory()
        vram_str=(' · %d MiB'%r['peakMiB']) if (r and r.get('peakMiB')) else ((' · GPU %d MiB'%vram) if vram else '')
        cps=p.v3_state().get('checkpoints',[]) if p else []
        cp_str=(' · V3:'+'→'.join(c['stage'] for c in cps)) if cps else ''
        self.summary.setText((('眼部专调 · 深棕虹膜' if p.data.get('eye_template') else '人工对照' if p.data['manual'] else ('FDE + 渲染反馈' if p.data.get('calibrated') else 'FDE 初始预测'))+vram_str+cp_str) if p else '')
        t_pix=aligned_pixmap(self.photo,512,zoom_mode) if (self.photo and Path(self.photo).exists() and self.hoverSplit.isChecked()) else None
        angles_map=p.v3_state().get('angles',{}) if p else {}
        for k,t in enumerate(self.tiles):
            has_slot=bool(r and k<len(r['ids']))
            t.setEnabled(bool(idle and has_slot))
            if not has_slot:
                t.setIcon(QIcon())
                t.setText('%02d'%(k+1))
                t.setChecked(False)
                t.set_split_pixmaps(None,None,False)
                continue
            i=r['ids'][k]
            p_img=p.preview(i)
            if angle_lbl!='0° 正脸' and i in angles_map and angle_lbl in angles_map[i]:
                ap_p=p.folder/angles_map[i][angle_lbl]
                if ap_p.exists():p_img=ap_p
            pix=QPixmap(str(p_img))
            if zoom_mode=='眼部':pix=pix.copy(135,140,242,200)
            elif zoom_mode=='鼻唇':pix=pix.copy(165,245,182,165)
            t.setIcon(QIcon(pix))
            c_pix=aligned_pixmap(p_img,512,zoom_mode) if (t_pix and angle_lbl=='0° 正脸') else None
            t.set_split_pixmaps(t_pix,c_pix,enabled=bool(t_pix and c_pix))
            t.setChecked(i in r['selected'])
            c=p.item(i)
            sim_tag=(' · %.0f%%'%(c['idSim']*100)) if 'idSim' in c else ''
            tag=('首选' if r['selected'] and r['selected'][0]==i else ('已选' if t.isChecked() else c['label']))
            t.setText('%02d   %s%s'%(k+1,('✓ '+c['label']) if tag=='首选' else tag,sim_tag if tag not in ('首选','已选') else ''))
            text=c['label']+' · '+i
            if 'idSim' in c:
                if 'arcSim' in c and 'sfaceSim' in c:
                    text+='\n综合身份相似度 %.1f%% (ArcFace %.1f%% · SFace %.1f%%)'%(c['idSim']*100,c['arcSim']*100,c['sfaceSim']*100)
                else:
                    text+='\n综合身份相似度 %.1f%%'%(c['idSim']*100)
            if 'iris' in c:text+='\n虹膜上下 %.3f  宽度 %.3f'%tuple(c['iris'])
            if 'detailError' in c:text+='\n眼睑 %.3f  虹膜 %.3f  眉毛 %.3f'%tuple(c['detailError'])
            t.setToolTip(text)
        for b in self.locks.values():b.setEnabled(bool(idle and r))
        self.focusBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.part.setEnabled(idle)
        self.zoom.setEnabled(idle)
        self.back.setEnabled(bool(idle and r and r['previous']>=0))
        self.wide.setEnabled(bool(idle and r))
        self.makeupBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.deepBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.overlayBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.v3EyeBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.v3HairBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.v3BrowBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.v3OverlayBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.v3RollbackBtn.setEnabled(bool(idle and p and len(cps)>1))
        self.angleBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.bodyMergeBtn.setEnabled(bool(idle and r and len(r['selected'])==1))
        self.next.setEnabled(bool(idle and r and r['selected']))
        self.out.setEnabled(bool(idle and r and len(r['selected'])==1))

if __name__=='__main__':
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app=QApplication(sys.argv)
    lock=QLockFile(str(WORK/'desktop.lock'))
    if not lock.tryLock(50):sys.exit('FaceLab 已打开')
    window=Window()
    if len(sys.argv)>1:
        window.attach(Project(Path(sys.argv[1])))
    elif (WORK/'last_project.txt').exists():
        lp=Path((WORK/'last_project.txt').read_text(encoding='utf8').strip())
        if (lp/'project.json').exists():
            try:window.attach(Project(lp))
            except Exception:pass
    window.show()
    sys.exit(app.exec_())
