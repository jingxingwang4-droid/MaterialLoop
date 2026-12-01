"""Native design planner with a coordinate-derived preview of the selected T33 scaffold."""
import json
from pathlib import Path
import secrets
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPainterPath
from PySide6.QtWidgets import QDialog, QWidget, QLineEdit, QSpinBox, QVBoxLayout, QGridLayout, QScrollArea, QFrame, QButtonGroup
from design_protocol import MODES, SCAFFOLDS
from engine_setup import EngineSetup, available
from widgets import box, button, combo, font, label, rule
from visual_effects import CloudMotion,sample_shape
from glass_ui import GlassDialog,card
from PySide6.QtGui import QPixmap,QRadialGradient
from PySide6.QtWidgets import QStyle,QStyleOptionSpinBox


class BudgetSpin(QSpinBox):
    def paintEvent(self,event):
        super().paintEvent(event)
        options=QStyleOptionSpinBox();self.initStyleOption(options)
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#38586b" if self.isEnabled() else "#93a3ab"),1.35,
                      Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap,Qt.PenJoinStyle.RoundJoin))
        for sub,direction in ((QStyle.SubControl.SC_SpinBoxUp,-1),(QStyle.SubControl.SC_SpinBoxDown,1)):
            area=self.style().subControlRect(QStyle.ComplexControl.CC_SpinBox,options,sub,self)
            center=QRectF(area).center();x,y=center.x(),center.y()
            p.drawLine(QPointF(x-2.8,y-direction),QPointF(x,y+direction*1.6))
            p.drawLine(QPointF(x,y+direction*1.6),QPointF(x+2.8,y-direction))
        p.end()


class ScaffoldDrawing(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(190,175)
        self.paths = [];self.cached=QPixmap()
        self.shape=np.empty((0,4));self.motion=CloudMotion(self,self.update)

    def load(self, root, scaffold):
        folder = root/"data/scaffolds/hexamer"/scaffold
        mapping = json.loads((folder/"scaffold_map.json").read_text(encoding="utf-8"))
        groups = {chain:g for g,chains in mapping["groups"].items() for chain in chains}
        coords = {}
        for line in (folder/"local_reference.pdb").read_text(encoding="ascii").splitlines():
            if line.startswith("ATOM  ") and line[12:16].strip()=="CA":
                coords.setdefault(line[21],[]).append([float(line[i:i+8]) for i in (30,38,46)])
        arrays = {c:np.asarray(v) for c,v in coords.items()}
        xyz = np.vstack(list(arrays.values()))
        center = xyz.mean(axis=0)
        _,_,axes = np.linalg.svd(xyz-center,full_matrices=False)
        factor = max(np.ptp((xyz-center)@axes.T,axis=0)[:2])
        self.paths = [];preview_points=[];preview_groups=[]
        for chain,points in arrays.items():
            points = ((points-center)@axes.T)/factor
            preview_points.append(points*np.array([.85,-.85,.85]))
            preview_groups.extend([0 if groups.get(chain)=="A" else 1]*len(points))
            for a,b in zip(points[:-1],points[1:]):
                self.paths.append((float(a[2]+b[2]),a[:2],b[:2],groups.get(chain)))
        self.paths.sort(key=lambda s:s[0]);self.cached=QPixmap()
        new_shape=sample_shape(np.vstack(preview_points),preview_groups,n=480)
        if len(self.shape):self.motion.begin(self.shape,new_shape)
        self.shape=new_shape
        self.update()
        return mapping

    def paintEvent(self,event):
        w,h=self.width(),self.height();dpr=self.devicePixelRatioF()
        if self.cached.isNull() or self.cached.deviceIndependentSize()!=self.size() or self.cached.devicePixelRatio()!=dpr:
            self.cached=QPixmap(round(w*dpr),round(h*dpr));self.cached.setDevicePixelRatio(dpr)
            self.cached.fill(Qt.GlobalColor.transparent);q=QPainter(self.cached);q.setRenderHint(QPainter.RenderHint.Antialiasing)
            scale=min(w*.85,h*.85)
            for z,a,b,g in self.paths:
                c=QColor("#7cb6ff" if g=="A" else "#ffa875");c.setAlphaF(max(.36,min(1,.78+z*.6)))
                q.setPen(QPen(c,max(1.2,2.9+z*1.6),Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
                q.drawLine(QPointF(w/2+a[0]*scale,h/2-a[1]*scale),QPointF(w/2+b[0]*scale,h/2-b[1]*scale))
            q.end()
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        grad=QRadialGradient(QPointF(w*.45,h*.40),max(1,max(w,h)*.76))
        grad.setColorAt(0,QColor("#263e4e"));grad.setColorAt(1,QColor("#101b2b"));p.setBrush(grad)
        p.setPen(Qt.PenStyle.NoPen);p.drawRoundedRect(self.rect(),10,10)
        p.setOpacity(self.motion.geometry_opacity());p.drawPixmap(0,0,self.cached);p.setOpacity(1)
        self.motion.draw(p,self.rect());p.end()


class DesignDialog(GlassDialog):
    def __init__(self, window):
        super().__init__(window)
        self.w=window
        self.job=None
        self.setWindowTitle("新建设计")
        self.setObjectName("DesignDialog")
        self.setMinimumWidth(535)
        outer=QVBoxLayout(self)
        outer.setContentsMargins(16,14,16,12)
        outer.setSpacing(7)
        outer.addWidget(label("新建设计",f=font("Microsoft YaHei UI",23,QFont.Weight.DemiBold)))
        body,bl=box(gap=9)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body);scroll.viewport().setAutoFillBackground(False);body.setAutoFillBackground(False);outer.addWidget(scroll,1)
        left,ll=card(True,(9,10,9,12),7)
        self.preview_column=left;left.setFixedWidth(208)
        bl.addWidget(left)
        self.drawing=ScaffoldDrawing()
        ll.addWidget(self.drawing,1)
        self.scaffold_title=label("",f=font("Georgia",24))
        ll.addWidget(self.scaffold_title)
        self.info=label("","Muted")
        self.info.setWordWrap(True)
        ll.addWidget(self.info)
        form,fl=card(True,(14,10,14,12),5)
        bl.addWidget(form,1)
        fl.addWidget(label("设计名称","Section"))
        self.title=QLineEdit()
        self.title.setText("T33 界面设计")
        self.title.setMaxLength(64)
        self.title.setAccessibleName("设计名称")
        fl.addWidget(self.title)
        fl.addWidget(label("起始骨架","Section"))
        selected=window.scene_id or ""
        self.scaffold_key=SCAFFOLDS[1] if selected.endswith(SCAFFOLDS[1]) else SCAFFOLDS[0]
        self.scaffold_group=QButtonGroup(self);self.scaffold_group.setExclusive(True)
        designs,dl=box(False,(4,3,4,3),3);designs.setObjectName("Scaffolds")
        for scaffold in SCAFFOLDS:
            choice=button(scaffold,lambda s=scaffold:self.choose_scaffold(s),"Mode")
            choice.setCheckable(True);choice.setChecked(scaffold==self.scaffold_key)
            self.scaffold_group.addButton(choice);dl.addWidget(choice,1)
        fl.addWidget(designs)
        fl.addWidget(label("设计模式","Section"))
        self.device=window.project.catalog.gpu()
        self.has_gpu=bool(self.device)
        self.mode_key="agent" if self.has_gpu else "sequence"
        self.saved_gpu=(2,1)
        self.mode_group=QButtonGroup(self);self.mode_group.setExclusive(True)
        choices=QWidget();choices.setObjectName("Modes");choices.setAccessibleName("设计模式")
        choice_grid=QGridLayout(choices);choice_grid.setContentsMargins(4,4,4,4);choice_grid.setSpacing(2)
        for index,(key,glyph) in enumerate((("agent","Workflow"),("rule","Waypoints"),("fixed","Layers"),("sequence","Spline"))):
            choice=button(MODES[key],lambda key=key:self.choose_mode(key),"Mode",glyph)
            choice.setCheckable(True);choice.setChecked(self.mode_key==key)
            choice.setEnabled(self.has_gpu or key=="sequence")
            self.mode_group.addButton(choice)
            choice_grid.addWidget(choice,index//2,index%2)
        fl.addWidget(choices)
        grid=QGridLayout()
        grid.setContentsMargins(0,2,0,2)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(5)
        fl.addLayout(grid)
        self.inputs={}
        for i,(key,title,low,high,default) in enumerate((("rounds","轮数",1,8,2),("generated","每轮生成",1,32,4),
                    ("predicted","每轮预测",1,8,1),("seed","随机种子",1,2100,1+secrets.randbelow(2100)))):
            grid.addWidget(label(title,"Caption"),0,i)
            spin=BudgetSpin()
            spin.setAccessibleName(title)
            spin.setRange(low,high)
            spin.setValue(default)
            spin.setMinimumHeight(29)
            grid.addWidget(spin,1,i)
            self.inputs[key]=spin
        fl.addStretch()
        bar,barl=card(False,(14,9,12,10),8,"bar");outer.addWidget(bar)
        description,details=box(True,gap=2);barl.addWidget(description,1)
        self.budget=label("","Section");details.addWidget(self.budget)
        self.message=label("","Muted");self.message.setWordWrap(True);details.addWidget(self.message)
        barl.addWidget(button("取消",self.reject,"TextButton"))
        self.submit=button("开始设计",self.launch,"Primary","Play")
        barl.addWidget(self.submit)
        for spin in self.inputs.values():
            spin.valueChanged.connect(self.update_budget)
        self.on_scaffold()
        self.on_mode()
        available=window.screen().availableGeometry()
        self.resize(min(805,available.width()-25),min(615,available.height()-35))

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,"preview_column"):self.preview_column.setVisible(event.size().width()>=680)

    def on_scaffold(self):
        name=self.scaffold_key
        root=self.w.project.root if (self.w.project.root/"data/scaffolds/hexamer"/name/"scaffold_map.json").is_file() else self.w.project.engine
        mapping=self.drawing.load(root,name)
        self.scaffold_title.setText(name)
        self.info.setText("局部六聚体 · 3A + 3B\n"+ "  /  ".join(f"{g} 链  {len(s)} aa" for g,s in mapping["sequences"].items()))

    def choose_scaffold(self,name):
        if name==self.scaffold_key:return
        self.scaffold_key=name
        self.on_scaffold()

    def on_mode(self):
        mode=self.mode_key
        cpu=mode=="sequence"
        for key in ("rounds","predicted"):
            self.inputs[key].setEnabled(not cpu)
        self.update_budget()

    def choose_mode(self,key):
        if key==self.mode_key:return
        previous=self.mode_key
        if key=="sequence":self.saved_gpu=(self.inputs["rounds"].value(),self.inputs["predicted"].value())
        self.mode_key=key
        if len(self.drawing.shape):self.drawing.motion.begin(self.drawing.shape,self.drawing.shape,detail=True)
        if previous=="sequence":
            self.inputs["rounds"].setValue(self.saved_gpu[0])
            self.inputs["predicted"].setValue(self.saved_gpu[1])
        self.on_mode()

    def update_budget(self):
        cpu=self.mode_key=="sequence"
        self.inputs["predicted"].setMaximum(min(8,self.inputs["generated"].value()))
        self.inputs["predicted"].setSpecialValueText("")
        if cpu:
            self.inputs["rounds"].setValue(1)
            self.inputs["predicted"].setMinimum(0)
            self.inputs["predicted"].setValue(0)
        else:
            self.inputs["predicted"].setMinimum(1)
        plan=self.plan()
        self.budget.setText(f"本次预算    {plan['rounds']*plan['generated']} 条序列    ·    {plan['rounds']*plan['predicted']} 次结构预测")
        if not cpu and self.device:
            free=(self.device["total"]-self.device["used"])/1024
            self.message.setText(f"{self.device['name'].replace('NVIDIA ','')}  ·  可用显存 {free:.1f} GiB")
        else:self.message.setText("")

    def plan(self):
        return dict(title=self.title.text().strip(),scaffold=self.scaffold_key,mode=self.mode_key,
                    **{k:v.value() for k,v in self.inputs.items()})

    def launch(self):
        if not available(self.w.project.engine, self.mode_key == "sequence"):
            EngineSetup(self, self.mode_key == "sequence").exec()
            if available(self.w.project.engine, self.mode_key == "sequence"):
                self.message.setText("计算环境已就绪，可以开始设计。")
            return
        try:
            self.job=self.w.jobs.start_design(self.plan())
        except (OSError,ValueError) as exc:
            self.message.setText(str(exc))
            return
        self.accept()
