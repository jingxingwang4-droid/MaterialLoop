"""MaterialLoop Studio. Native Qt desktop application and OpenGL viewport."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE/'runtime'))

from PySide6.QtCore import Qt,QSize,QTimer,QSettings
from PySide6.QtGui import QAction,QFont,QIcon,QKeySequence,QShortcut,QSurfaceFormat,QColor,QPainter,QPixmap
from PySide6.QtNetwork import QLocalServer,QLocalSocket
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QToolButton,
    QButtonGroup,QStackedWidget,QSplitter,QCheckBox,QSlider,QSizePolicy,QDialog,QMessageBox,QFileDialog,
    QScrollArea,QMenu,QListWidget,QLineEdit,QListWidgetItem)
import numpy as np
from atlas_view import AtlasView,font,BLUE,ORANGE
from molecule import load_model,AA,GROUPS
from widgets import (STYLE,Mark,Sequence,LayerRow,SwitchRow,box,button,tool,combo,icon,label,mono,rule,number)
from project_data import DesktopProject
from structures import coordinate_source,inside
from jobs import Jobs
from native_panels import Pages,save_text,dialog,description
from design_dialog import DesignDialog
from engine_setup import default_engine
from visual_effects import GlassPanel,PageParticles
from glass_ui import Desktop,card

FROZEN = getattr(sys,"frozen",False)
BUNDLE = Path(sys.executable).parent if FROZEN else HERE.parent
if FROZEN and not (BUNDLE/"engine").is_dir() and (BUNDLE/"发布/MaterialLoop Studio/engine").is_dir():
    BUNDLE = BUNDLE/"发布/MaterialLoop Studio"
GALLERY = HERE/"gallery" if FROZEN or (HERE/"gallery").is_dir() else HERE/".pack/gallery"
DEFAULT_WORK = Path(os.environ.get("LOCALAPPDATA",str(Path.home())))/"MaterialLoop Studio"/"workspace"

NAV=[("结构图谱","Atom"),("Agent","Workflow"),("候选库","FlaskConical"),("对照","ChartNoAxesCombined"),("日志","ScrollText")]
MODES=[("hybrid","组合"),("surface","表面"),("ribbon","丝带"),("balls","球棍")]
KINDS={"assembly":"完整纳米笼","local":"局部六聚体","crystal":"实验晶体","prediction":"候选预测"}


class Window(QMainWindow):
    def __init__(self,root,workspace=None,engine=None):
        super().__init__();self.setWindowTitle("MaterialLoop Studio  ·  分子结构图谱");self.setWindowIcon(QIcon(str(HERE/"assets/studio.ico")))
        self.resize(1430,885);self.setMinimumSize(730,445)
        self.project=DesktopProject(root,workspace or DEFAULT_WORK,engine or default_engine(BUNDLE))
        self.jobs=Jobs(self.project,self.project.workspace/"jobs");self.active_design=None
        self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix="atlas-reader")
        self.snapshot={};self.pending=None;self.geom=None;self.scene_id=None;self.srcsig=None;self.page_idx=0;self.requested=None
        self.distance_start=None;self.navbtn=[];self.modebtn={};self.groupchecks=[];self.source_key=None
        rootw=Desktop();self.setCentralWidget(rootw);bl=QVBoxLayout(rootw)
        bl.setContentsMargins(11,8,11,5);bl.setSpacing(8)
        top,tl=card(False,(11,4,12,5),5,"bar");top.setFixedHeight(61);bl.addWidget(top)
        tl.addWidget(Mark());brand=label("MaterialLoop",f=font("Georgia",25));tl.addWidget(brand);self.studio_word=label("Studio",f=font("Georgia",22,italic=True));self.studio_word.setStyleSheet("color:#566f83");tl.addWidget(self.studio_word)
        tl.addSpacing(18);div=rule(True);div.setFixedHeight(23);tl.addWidget(div);tl.addSpacing(9)
        self.ng=QButtonGroup(self);self.ng.setExclusive(True)
        for i,(name,glyph) in enumerate(NAV):
            b=button(name,lambda k=i:self.go(k),"Pivot",glyph);b.setCheckable(True);b.setToolTip(name)
            self.ng.addButton(b,i);self.navbtn.append(b);tl.addWidget(b)
        tl.addStretch();tl.addWidget(tool("CircleHelp","操作指南   F1",self.help))
        tl.addWidget(tool("FolderOpen","打开已有项目结果",self.open_project))
        tl.addWidget(tool("Search","查找结构或页面   Ctrl+K",self.find))
        self.export_btn=button("导出",self.export_menu,"TextButton","Download");tl.addWidget(self.export_btn)
        self.new_button=button("新建设计",self.new_design,"Primary","Play","#2e5685");tl.addWidget(self.new_button)
        self.stack=QStackedWidget();bl.addWidget(self.stack,1)
        self.atlas_page=self.make_atlas();self.stack.addWidget(self.atlas_page)
        self.pages=Pages(self)
        for p in (self.pages.agent,self.pages.candidates,self.pages.compare,self.pages.logs):self.stack.addWidget(p)
        self.page_fx=PageParticles(self.stack)
        self.pages.tabs.currentChanged.connect(lambda *_:self.page_fx.play() if self.page_idx==1 else None)
        for selector in (self.pages.strategy,self.pages.runs,self.pages.compare_group):selector.activated.connect(lambda *_:self.page_fx.play())
        self.status=self.statusBar();self.status.setSizeGripEnabled(True);self.device=label("正在读取本机 GPU","Caption");self.status.addPermanentWidget(self.device);self.status.addPermanentWidget(label("   ","Caption"))
        self.status.showMessage("正在打开项目",4000);self.go(0)
        for key,fn in [('Ctrl+N',self.new_design),('Ctrl+O',self.open_project),('Ctrl+K',self.find),('Ctrl+S',self.export_png),('F11',self.fullscreen),('F1',self.help),('R',lambda:self.view.reset() if self.page_idx==0 else None)]:
            QShortcut(QKeySequence(key),self,activated=fn)
        for i,(k,_) in enumerate(MODES,1):
            shortcut=QShortcut(QKeySequence(str(i)),self.atlas_page,activated=lambda k=k:self.set_mode(k))
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.watch=QTimer(self);self.watch.setInterval(65);self.watch.timeout.connect(self.poll);self.watch.start()
        self.live=QTimer(self);self.live.setInterval(4200);self.live.timeout.connect(self.refresh);self.live.start();self.refresh()

    def make_atlas(self):
        q,l=box(True);self.split=QSplitter();self.split.setHandleWidth(9);l.addWidget(self.split,1)
        left,ll=box(True,gap=7);self.split.addWidget(left)
        self.view=AtlasView();ll.addWidget(self.view,1);self.view.picked.connect(self.selected)
        bar=GlassPanel(self.view,(8,6,8,7));bb=bar.layout_
        self.view.mode_dock=bar
        self.mg=QButtonGroup(self);self.mg.setExclusive(True)
        for (k,name),glyph in zip(MODES,["Layers","Hexagon","Spline","Waypoints"]):
            b=button(name,lambda k=k:self.set_mode(k),"Mode",glyph);b.setCheckable(True);b.setToolTip(("A 组分丝带与 B 组分表面" if k=="hybrid" else name+"表示")+f"   {len(self.modebtn)+1}");self.mg.addButton(b);self.modebtn[k]=b;bb.addWidget(b)
        self.modebtn['hybrid'].setChecked(True);bar.adjustSize();bar.mark(self.modebtn['hybrid'],False);bar.raise_()
        nav=GlassPanel(self.view,(6,4,6,5));nl=nav.layout_;self.view.nav_dock=nav
        for glyph,tip,fn in [('ZoomOut','缩小',lambda:self.view.zoom(1/1.2)),('ZoomIn','放大',lambda:self.view.zoom(1.2)),('Focus','复位视角  R',lambda:self.view.reset())]:
            nl.addWidget(tool(glyph,tip,fn))
        spin=tool('Orbit','自动旋转',self.toggle_spin);spin.setCheckable(True);self.spin_btn=spin;nl.addWidget(spin);nl.addWidget(tool('Maximize','专注视图  F11',self.fullscreen));nav.adjustSize();nav.raise_()
        bar.track_controls();nav.track_controls()
        self.seq_box,sl=card(True,(14,6,14,4),0);ll.addWidget(self.seq_box)
        sb,sbl=box(False,(0,1,0,1),9);sl.addWidget(sb);sbl.addWidget(label("链序列","Section"));self.chain=combo();self.chain.setMinimumWidth(82);sbl.addWidget(self.chain);self.chain.currentIndexChanged.connect(self.sequence)
        self.seq_caption=label("","Caption");sbl.addWidget(self.seq_caption);sbl.addStretch();sbl.addWidget(tool("Download","导出当前链 FASTA",self.export_fasta))
        self.chain.activated.connect(lambda *_:self.view.detail_transition())
        self.seq=Sequence();sl.addWidget(self.seq);self.seq.activated.connect(self.view.select)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QScrollArea.Shape.NoFrame);scroll.setMinimumWidth(235);scroll.setMaximumWidth(360)
        self.inspect,self.il=box(True,(0,0,1,0),7);scroll.setWidget(self.inspect)
        scroll.viewport().setAutoFillBackground(False);self.inspect.setAutoFillBackground(False)
        self.inspector_scroll=scroll;self.split.addWidget(scroll)
        self.split.setStretchFactor(0,1);self.split.setStretchFactor(1,0);self.split.setSizes([1040,260])
        source_card,il=card(True,(15,12,15,12),6);self.il.addWidget(source_card)
        title=label("结构检查器",f=font("Microsoft YaHei UI",19,QFont.Weight.DemiBold));il.addWidget(title)
        self.sources=combo();self.sources.setMinimumHeight(30);il.addWidget(self.sources);self.sources.currentIndexChanged.connect(self.source_selected)
        self.scope=combo();self.scope.addItem("完整纳米笼 · 24 链","assembly");self.scope.addItem("局部六聚体 · 6 链","local");self.scope.currentIndexChanged.connect(self.scope_selected);il.addWidget(self.scope)
        il.addSpacing(5);il.addWidget(rule())
        metrics,ml=box(gap=12)
        self.metric_chain=self.add_metric(ml,"链数");self.metric_res=self.add_metric(ml,"残基数");il.addWidget(metrics)
        layers,il=card(True,(15,10,15,12),3);self.il.addWidget(layers);il.addWidget(label("组分可见性","Section"))
        for i,(key,col) in enumerate([('A',BLUE),('B',ORANGE),('X','#687c80')]):
            ck=LayerRow(key,col);ck.toggled.connect(lambda on,k=i:self.group_visible(k,on));il.addWidget(ck);self.groupchecks.append(ck)
        il.addSpacing(4);il.addWidget(label("显示与测量","Section"))
        self.iface=SwitchRow("界面接触");self.iface.toggled.connect(self.contacts);il.addWidget(self.iface)
        self.tags=SwitchRow("组分标注");self.tags.setChecked(True);self.tags.toggled.connect(self.toggle_tags);il.addWidget(self.tags)
        self.distance_btn=button("残基测距",self.measure,"Action","Crosshair","#29589e");il.addWidget(self.distance_btn)
        self.distance_label=label("","Caption");self.distance_label.setWordWrap(True);self.distance_label.hide();il.addWidget(self.distance_label)
        record_card,il=card(True,(15,12,15,12),5);self.il.addWidget(record_card);self.record_title=label("设计记录","Section");il.addWidget(self.record_title)
        self.record=label("暂无记录","Caption");self.record.setWordWrap(True);il.addWidget(self.record)
        il.addWidget(button("Agent 控制台",lambda:self.go(1),"Action","ArrowUpRight","#29589e"));self.il.addStretch()
        self.provenance=label("","Caption");self.provenance.setWordWrap(True);il.addWidget(self.provenance)
        return q

    def add_metric(self,layout,title):
        w,l=box(True,gap=0);value=label("—",f=font("Georgia",29));l.addWidget(value);l.addWidget(label(title,"Caption"));layout.addWidget(w,1);return value
    def notify(self,text):self.status.showMessage(str(text),5000)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if not hasattr(self,"new_button"):return
        width=event.size().width()
        self.studio_word.setVisible(width>=1040)
        for i,b in enumerate(self.navbtn):
            txt=NAV[i][0] if width>=920 else ""
            if b.text()!=txt:b.setText(txt);b.updateGeometry()
    def new_design(self):
        d=DesignDialog(self)
        if d.exec() and d.job:
            self.active_design=d.job["id"]
            self.go(1);self.pages.tabs.setCurrentWidget(self.pages.task_table)
            self.project.designs.updated=-100
            self.refresh();self.notify("设计已启动 · "+d.job["label"])
    def open_project(self):
        path=QFileDialog.getExistingDirectory(self,"打开已有 MaterialLoop 项目")
        if not path:return
        root=Path(path)
        if not (root/"data/manifests/selection_hexamer.json").is_file():
            QMessageBox.information(self,"无法打开项目","请选择含有 data/manifests/selection_hexamer.json 的 MaterialLoop 项目文件夹。");return
        if self.pending:self.pending.cancel();self.pending=None
        if self.geom:self.geom.cancel();self.geom=None
        self.project=DesktopProject(root,self.project.workspace,self.project.engine);self.jobs.project=self.project
        self.srcsig=None;self.requested=None;self.scene_id=None;self.pages.signature.clear()
        self.refresh();self.notify("已打开项目结果 · "+root.name)
    def go(self,idx):
        changed=self.page_idx!=idx
        self.page_idx=idx;self.stack.setCurrentIndex(idx);self.navbtn[idx].setChecked(True)
        if changed and hasattr(self,'page_fx'):
            if idx==0:self.view.detail_transition()
            else:self.page_fx.play()
        if idx==4 and hasattr(self,'pages'):self.pages.read_log()
    def refresh(self):
        if self.pending is None:self.pending=self.pool.submit(lambda:(self.project.snapshot(),self.jobs.list()))
    def poll(self):
        if self.pending is not None and self.pending.done() and not (self.page_idx==0 and self.view.motion.active):
            f=self.pending;self.pending=None
            try:self.accept_snapshot(*f.result())
            except Exception as exc:self.notify(str(exc))
        if self.geom is not None and self.geom.done():
            f=self.geom;self.geom=None
            try:self.accept_model(f.result())
            except Exception as exc:
                self.view.motion.target(self.view.cloud_shape());self.view.loading="读取结构失败";self.requested=None if not self.scene_id else self.scene_id;self.view.redraw();self.notify(str(exc))
    def accept_snapshot(self,snap,jobs):
        self.snapshot=snap;self.pages.update(snap,jobs)
        gpu=snap.get('gpu')
        self.device.setText((gpu['name'].replace("NVIDIA ","")+"    ·    显存 "+f"{gpu['used']/1024:.1f} / {gpu['total']/1024:.1f} GiB") if gpu else "本机 CPU")
        choices=[s for s in snap['scenes'] if s['kind']!='assembly']
        sig=tuple(s['id'] for s in choices)
        if sig!=self.srcsig:
            self.srcsig=sig;self.sources.blockSignals(True);old=self.sources.currentData();self.sources.clear()
            for s in choices:
                tag="公开案例预测" if s['id'].startswith('public.') else "候选复核" if s['id'].startswith('review.') else KINDS[s['kind']] if s['kind']!='local' else "设计"
                self.sources.addItem(f"{s['label']}   ·   {tag}",s['id'])
            self.sources.setCurrentIndex(max(0,self.sources.findData(old)));self.sources.blockSignals(False)
        if not self.requested:
            sid=next((s['id'] for s in snap['scenes'] if s['kind']=='assembly'),None)
            if sid:self.open_scene(sid,switch_page=False)
            elif choices:self.open_scene(choices[0]['id'],switch_page=False)
            else:self.view.loading="等待项目结构文件";self.view.redraw()
        event=next((x for x in snap['decisions'] if x['strategy']=='agent'),None)
        probe=next((x for x in snap['candidates'] if x.get('strategy')=='probe'),None)
        if event:
            is_user_run=(self.project.workspace/"experiments/runs"/event["run"]/"design.json").is_file()
            self.record_title.setText("本机设计记录" if is_user_run else "归档设计记录")
            self.record.setText(f"{event['scaffold']} · 第 {event['round']} 轮\n"+str((event.get('action') or {}).get('name') or "当前轮状态已写入"))
        elif probe:self.record.setText(f"探针评估已写入 · {probe.get('scaffold','')}\nQ  {number(probe.get('q'))}     接触 F1  {number(probe.get('contact_f1'))}")
        else:self.record.setText(f"本地工具文件就绪 {sum(t['ready'] for t in snap['tools'])} / {len(snap['tools'])}  ·  等待首条评估")
    def source_selected(self,*_):
        sid=self.sources.currentData()
        if sid:
            if sid.startswith('local.') and self.scope.currentData()=='assembly':sid=sid.replace('local.','assembly.',1)
            self.open_scene(sid)
    def scope_selected(self,*_):
        sid=self.sources.currentData()
        if sid and sid.startswith('local.'):self.open_scene(self.scope.currentData()+'.'+sid.split('.',1)[1])
    def open_scene(self,sid,switch_page=True):
        spec=self.project.specs.get(sid)
        if not spec:return
        if switch_page:self.go(0)
        if self.requested==sid and (self.geom is not None or self.scene_id==sid):return
        self.view.begin_scene()
        self.requested=sid
        if self.geom is not None:self.geom.cancel()
        self.view.loading="正在载入 "+spec['label'];self.view.redraw()
        source_root=self.project.base_for(spec)
        stamp=inside(source_root,spec['path']).stat().st_mtime_ns
        self.geom=self.pool.submit(load_model,source_root,json.dumps(spec,sort_keys=True),stamp)
        self.sources.blockSignals(True);key=sid.replace('assembly.','local.',1) if sid.startswith('assembly.') else sid
        self.sources.setCurrentIndex(self.sources.findData(key));self.sources.blockSignals(False)
        self.scope.blockSignals(True);self.scope.setEnabled(spec['kind'] in ('assembly','local'));self.scope.setCurrentIndex(self.scope.findData(spec['kind']))
        self.scope.blockSignals(False)
    def accept_model(self,m):
        if m.id!=self.requested:return
        self.scene_id=m.id;self.distance_start=None;self.measuring=False;self.distance_btn.setText("残基测距");self.distance_label.hide()
        self.view.set_model(m);self.metric_chain.setText(str(len(m.chains)));self.metric_res.setText(f"{len(m.residues):,}")
        self.chain.blockSignals(True);self.chain.clear()
        for cid,(g,rs) in m.chains.items():self.chain.addItem("链 "+cid,cid)
        self.chain.setCurrentIndex(0);self.chain.blockSignals(False);self.sequence()
        for i,ck in enumerate(self.groupchecks):
            ids=[cid for cid,(grp,_) in m.chains.items() if GROUPS.get(grp)==i];ck.setVisible(bool(ids));ck.blockSignals(True);ck.setChecked(True);ck.blockSignals(False);ck.count=len(ids);ck.update()
        self.iface.blockSignals(True);self.iface.setChecked(False);self.iface.setEnabled(bool(m.contact_count));self.iface.setText(f"界面接触 ({m.contact_count})" if m.contact_count else "界面接触");self.iface.blockSignals(False)
        self.provenance.setText({"local":"Zenodo 8278877","assembly":"Zenodo 8278877","crystal":"PDB · "+m.label,"prediction":"本地预测"}[m.kind])
        self.notify(f"{m.label}  ·  {KINDS[m.kind]}  ·  {len(m.atoms):,} 原子")
    def set_mode(self,key):
        self.modebtn[key].setChecked(True);self.view.mode_dock.mark(self.modebtn[key]);self.view.set_mode(key)
    def toggle_spin(self):self.view.toggle_spin(self.spin_btn.isChecked());self.view.detail_transition()
    def toggle_tags(self,on):self.view.labels=on;self.view.detail_transition();self.view.redraw()
    def group_visible(self,i,on):self.view.set_layer(i,on)
    def contacts(self,on):self.view.contacts=on;self.view.detail_transition();self.view.redraw()
    def sequence(self,*_):
        if not self.view.model:return
        cid=self.chain.currentData()
        if cid not in self.view.model.chains:return
        g,rs=self.view.model.chains[cid];core=[]
        if self.view.model.kind=='local':
            s=next((s for s in self.snapshot['scaffolds'] if s['id']==self.view.model.label),None)
            if s:core=s['core'].get(g,[])
        self.seq.data(rs,g,core);self.seq_caption.setText(f"组分 {g}  ·  {len(rs)} aa")
    def selected(self,r):
        if r is None:return
        i=self.chain.findData(r['chain'])
        if self.chain.currentIndex()!=i:self.chain.setCurrentIndex(i)
        self.seq.select(r)
        text=f"链 {r['chain']} · {r['name']} {r['index']}"
        if getattr(self,'measuring',False):
            if self.distance_start is None:self.distance_start=r;self.distance_label.setText(text+"  →  选择第二残基")
            else:
                a=self.distance_start;d=np.linalg.norm(a['ca']-r['ca'])
                self.distance_label.setText(f"Cα–Cα   {d:.2f} Å\n{a['chain']} {a['name']} {a['index']}  →  {r['chain']} {r['name']} {r['index']}")
                self.measuring=False;self.distance_start=None;self.distance_btn.setText("残基测距")
        self.notify(text)
    def measure(self):
        if not self.view.model:return
        if getattr(self,'measuring',False):self.measuring=False;self.distance_start=None;self.distance_btn.setText("残基测距");self.distance_label.hide();return
        self.distance_start=None;self.measuring=True;self.distance_btn.setText("取消测距");self.distance_label.setText("点选两个残基");self.distance_label.show()
    def fullscreen(self):
        if self.isFullScreen():self.showNormal();self.inspector_scroll.show();self.seq_box.show()
        else:self.go(0);self.showFullScreen();self.inspector_scroll.hide();self.seq_box.hide()
        self.view.detail_transition()
    def keyPressEvent(self,e):
        if e.key()==Qt.Key.Key_Escape and self.isFullScreen():self.fullscreen();return
        super().keyPressEvent(e)
    def export_menu(self):
        menu=QMenu(self)
        for txt,fn in [('当前视图 PNG',self.export_png),('原始坐标 PDB / mmCIF',self.export_coords),('当前链 FASTA',self.export_fasta)]:
            a=menu.addAction(txt);a.triggered.connect(fn)
        menu.exec(self.export_btn.mapToGlobal(self.export_btn.rect().bottomLeft()))
    def export_png(self):
        if not self.view.model:return
        name=self.view.model.label+'-'+self.view.mode+'.png';path,_=QFileDialog.getSaveFileName(self,"导出视图",name,"PNG (*.png)")
        if path:
            self.go(0);self.view.mode_dock.hide();self.view.nav_dock.hide();QApplication.processEvents()
            try:
                if self.view.grab().save(path,'PNG'):self.notify("已导出 "+path)
            finally:self.view.mode_dock.show();self.view.nav_dock.show()
    def export_coords(self):
        s=self.project.specs.get(self.scene_id)
        if not s:return
        path,_=QFileDialog.getSaveFileName(self,"导出原始坐标",s['label']+'-'+s['kind']+'.'+s['format'],"坐标文件 (*."+s['format']+")")
        if path:Path(path).write_bytes(coordinate_source(self.project.base_for(s),s));self.notify("已导出坐标")
    def export_fasta(self):
        if not self.view.model:return
        cid=self.chain.currentData();g,rs=self.view.model.chains[cid];seq=''.join(AA.get(r['name'],'X') for r in rs)
        path=save_text(self,self.view.model.label+'-'+cid+'.fasta',f">{self.view.model.label} chain_{cid} resolved_coordinates\n"+'\n'.join(seq[i:i+70] for i in range(0,len(seq),70))+'\n',"FASTA (*.fasta)")
        if path:self.notify("已导出当前链的已解析序列")
    def find(self):
        d,l=dialog(self,"快速查找",450,410);q=QLineEdit();q.setPlaceholderText("输入骨架、PDB 编号或页面名");l.addWidget(q);ls=QListWidget();l.addWidget(ls)
        entries=[(v[0],i) for i,v in enumerate(NAV)]+[(s['label']+'  ·  '+KINDS[s['kind']],s['id']) for s in self.snapshot.get('scenes',[])]
        def fill():
            ls.clear()
            for t,val in entries:
                if q.text().lower() in t.lower():
                    it=QListWidgetItem(t);it.setData(Qt.ItemDataRole.UserRole,val);ls.addItem(it)
            if ls.count():ls.setCurrentRow(0)
        def choose():
            if not ls.currentItem():return
            v=ls.currentItem().data(Qt.ItemDataRole.UserRole);d.accept()
            if isinstance(v,int):self.go(v)
            else:self.open_scene(v)
        q.textChanged.connect(fill);ls.itemActivated.connect(lambda *_:choose());q.returnPressed.connect(choose);fill();q.setFocus();d.exec()
    def help(self):
        QMessageBox.information(self,"快捷键与视图","左键拖动：旋转\n右键 / Shift+拖动：平移\n滚轮：缩放\n1–4：组合 / 表面 / 丝带 / 球棍\nR：复位视角    F11：全屏\nCtrl+N：新建设计    Ctrl+K：快速查找    Ctrl+S：导出 PNG")
    def closeEvent(self,e):
        self.live.stop();self.watch.stop();self.view.spin.stop();self.view.motion.stop();self.view.glass_timer.stop();self.pool.shutdown(wait=False,cancel_futures=True);super().closeEvent(e)


def configure(software=False):
    if software:QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL)
    fmt=QSurfaceFormat();fmt.setVersion(3,3);fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24);fmt.setSamples(4);fmt.setSwapInterval(0);QSurfaceFormat.setDefaultFormat(fmt)
def application():
    app=QApplication(sys.argv);app.setApplicationName("MaterialLoop Studio");app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setWindowIcon(QIcon(str(HERE/"assets/studio.ico")));app.setFont(font("Microsoft YaHei UI",13));app.setStyleSheet(STYLE.replace('font-family:"Microsoft YaHei UI","Segoe UI";font-size:13px;',''));return app
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,default=GALLERY)
    p.add_argument('--workspace',type=Path,default=DEFAULT_WORK)
    p.add_argument('--engine',type=Path,help='Path to the engine folder from the full Windows distribution')
    p.add_argument('--software',action='store_true')
    args=p.parse_args()
    configure(args.software);app=application();name='MaterialLoopStudio-'+hashlib.sha256(str(args.workspace.resolve()).casefold().encode()).hexdigest()[:12]
    socket=QLocalSocket();socket.connectToServer(name)
    if socket.waitForConnected(250):socket.write(b'raise');socket.flush();socket.waitForBytesWritten(100);return 0
    server=QLocalServer()
    if not server.listen(name):return 1
    win=Window(args.project,args.workspace,args.engine);available=app.primaryScreen().availableGeometry()
    win.resize(min(1430,available.width()-26),min(885,available.height()-48));win.show()
    def bring():
        while server.hasPendingConnections():
            c=server.nextPendingConnection();c.disconnectFromServer();c.deleteLater()
        if win.isMinimized():win.showNormal()
        win.raise_();win.activateWindow()
    server.newConnection.connect(bring);return app.exec()
if __name__=='__main__':
    sys.exit(main())
