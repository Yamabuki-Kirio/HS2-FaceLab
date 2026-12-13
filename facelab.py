import sys,os,time,traceback
from pathlib import Path
if sys.stderr is None:sys.stderr=open(Path(__file__).resolve().parent/"workspace/startup.log","a",encoding="utf8")
if sys.stdout is None:sys.stdout=sys.stderr
from PyQt5.QtCore import Qt,QThread,pyqtSignal,QSize,QLockFile
from PyQt5.QtGui import QPixmap,QIcon
from PyQt5.QtWidgets import (QApplication,QWidget,QHBoxLayout,QVBoxLayout,QGridLayout,QLabel,
    QPushButton,QToolButton,QFileDialog,QMessageBox,QCheckBox,QComboBox,QSizePolicy)
from engine.project import Project,WORK,PROJECTS,validate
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
        self.zoom.toggled.connect(self.refresh)
        top.addWidget(self.zoom)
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
        left.addSpacing(12)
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
        if self.photo:
            ref=QPixmap(str(self.photo))
            if self.zoom.isChecked() and p:
                try:
                    if not hasattr(p,'eye_rect'):
                        from engine.vision import detectors,image
                        rgb=image(self.photo)
                        lm=detectors()[1].process(rgb).multi_face_landmarks[0].landmark
                        l,h=ref.width(),ref.height()
                        cx=(lm[468].x+lm[473].x)*l/2
                        cy=(lm[468].y+lm[473].y)*h/2
                        span=(lm[473].x-lm[468].x)*l
                        p.eye_rect=(int(cx-span*1.15),int(cy-span*.9),int(span*2.3),int(span*1.9))
                    ref=ref.copy(*p.eye_rect)
                except (ValueError,TypeError,IndexError):pass
            self.ref.setPixmap(ref.scaled(255,255,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        if idle and r:self.status.setText('已载入项目 · '+p.folder.name)
        self.title.setText(('第 %d 轮   /   已选 %d'%(r['depth'],len(r['selected']))) if r else 'HS2   /   正脸优选')
        self.summary.setText(('眼部专调 · 深棕虹膜' if p.data.get('eye_template') else '人工对照' if p.data['manual'] else ('FDE + 渲染反馈' if p.data.get('calibrated') else 'FDE 初始预测'))+('   ·   %d MiB'%r['peakMiB'] if r['peakMiB'] else '') if r else '')
        t_pix=aligned_pixmap(self.photo,512,self.zoom.isChecked()) if (self.photo and Path(self.photo).exists() and self.hoverSplit.isChecked()) else None
        for k,t in enumerate(self.tiles):
            t.setEnabled(bool(idle and r))
            if not r:
                t.setIcon(QIcon())
                t.setText('%02d'%(k+1))
                t.setChecked(False)
                t.set_split_pixmaps(None,None,False)
                continue
            i=r['ids'][k]
            p_img=p.preview(i)
            pix=QPixmap(str(p_img))
            if self.zoom.isChecked():pix=pix.copy(135,140,242,200)
            t.setIcon(QIcon(pix))
            c_pix=aligned_pixmap(p_img,512,self.zoom.isChecked()) if t_pix else None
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
    window.show()
    sys.exit(app.exec_())
