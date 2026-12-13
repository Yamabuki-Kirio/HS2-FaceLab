"""Local export review, with immutable per-export references."""
from PyQt5.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QLineEdit,QMessageBox
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from engine.project import digest
from engine.split_view import SplitLabel,aligned_pixmap
import os

class Review(QDialog):
    def __init__(self,parent,p):
        super().__init__(parent)
        self.p=p
        self.setWindowTitle('FaceLab · 重载对比')
        layout=QVBoxLayout(self)
        self.pick=QComboBox()
        self.items=list(reversed(p.data['exports']))
        for e in self.items:self.pick.addItem('人物卡   '+e['file']+'     /     候选 '+e['id'][:8])
        layout.addWidget(self.pick)
        self.pics=QHBoxLayout()
        layout.addLayout(self.pics)
        self.note=QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        row=QHBoxLayout()
        layout.addLayout(row)
        self.choice=QComboBox()
        row.addWidget(self.choice)
        self.feedback=QLineEdit()
        self.feedback.setPlaceholderText('哪些部位更像？哪些需要继续调整？')
        row.addWidget(self.feedback,1)
        for text,fn in [('保存评价',self.save),('打开导出目录',self.directory),('返回优选',self.accept)]:
            b=QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.pick.currentIndexChanged.connect(self.show_item)
        self.show_item(0)
    def directory(self):
        os.startfile(str(self.p.folder/'exports'))
    def show_item(self,k):
        while self.pics.count():
            self.pics.takeAt(0).widget().deleteLater()
        e=self.items[k]
        p=self.p
        dest=p.folder/'exports'
        card=dest/e['file']
        check=dest/(card.stem+'_reload.png')
        if digest(card)!=e['hash'] or (e.get('reload_hash') and digest(check)!=e['reload_hash']):
            self.note.setText('文件已改变，请重新导出核对')
            return
        first=e.get('first')
        if not first:
            r=next(r for r in p.data['rounds'] if e['id'] in r['ids'])
            first=r['first'] if r['depth']>1 else e['id']
        columns=[('参考照片',p.folder/'target.png'),('首轮首选',p.preview(first)),('最终卡重载',check)]
        if (p.folder/'reference.png').exists():columns.append(('已有 FDE 卡',p.folder/'reference.png'))
        else:
            baseline=next((i for i,c in p.data['candidates'].items() if c['label']=='FDE 基础'),None)
            if baseline:columns.append(('FDE 基础参数',p.preview(baseline)))
        side=min(372,(self.screen().availableGeometry().width()-110)//len(columns))
        self.choice.clear()
        self.choice.addItems(['尚未评价']+[c[0]+'更像' for c in columns[1:]]+['都不像','难以判断'])
        self.choice.setCurrentText(e.get('verdict','尚未评价'))
        self.feedback.setText(e.get('feedback',''))
        t_pix=aligned_pixmap(p.folder/'target.png',512,False)
        for idx,(title,path) in enumerate(columns):
            from PyQt5.QtWidgets import QWidget
            box=QWidget()
            col=QVBoxLayout(box)
            col.setContentsMargins(0,8,0,8)
            if idx>0 and t_pix:
                c_pix=aligned_pixmap(path,512,False)
                face=SplitLabel(t_pix,c_pix)
                face.setToolTip('鼠标悬停并左右滑动：1:1 瞳距对齐对比原照片与模型')
            else:
                face=QLabel()
            face.setAlignment(Qt.AlignCenter)
            face.setFixedSize(side,side)
            face.setPixmap(QPixmap(str(path)).scaled(side,side,Qt.KeepAspectRatio,Qt.SmoothTransformation))
            col.addWidget(face)
            col.addWidget(QLabel(title,alignment=Qt.AlignCenter))
            self.pics.addWidget(box)
        self.note.setText('重载与所选预览的面部像素平均差 %.3f / 255（悬停右侧对比图可左右滑帘对照原照片）。该值只检查导出一致性，长相由你判断。'%e['mae'])
    def save(self):
        e=self.items[self.pick.currentIndex()]
        e.update(verdict=self.choice.currentText(),feedback=self.feedback.text())
        self.p.save()
        self.note.setText('评价已保存在当前项目。可返回历史轮次，围绕更像的脸继续调整。')
