from pathlib import Path
import xml.etree.ElementTree as ET
from PySide6.QtCore import Qt,QSize,QPointF,Signal,QRectF,QByteArray,QVariantAnimation,QEasingCurve,QRect
from PySide6.QtGui import QColor,QIcon,QPainter,QPixmap,QPen,QFont,QLinearGradient,QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QWidget,QLabel,QToolButton,QPushButton,QFrame,QHBoxLayout,QVBoxLayout,
    QAbstractScrollArea,QSizePolicy,QTableWidget,QTableWidgetItem,QHeaderView,QAbstractItemView,
    QComboBox,QDialog,QDialogButtonBox,QLineEdit,QFileDialog,QAbstractButton)
from atlas_view import font,BLUE,ORANGE
from molecule import AA
from glass_ui import material
from display_tween import DisplayTween

ROOT=Path(__file__).resolve().parent
SHEET=ET.parse(ROOT/'assets/icons.svg').getroot()
ICONS={el.get("id"):b"".join(ET.tostring(c) for c in el) for el in SHEET.iter() if el.get("id")}
ICON_CACHE={}
def icon(name,color="#27353a",px=20):
    key=(name,color,px)
    if key not in ICON_CACHE:
        body=ICONS.get(name,b"")
        svg=(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'.encode()+body+b'</svg>')
        pm=QPixmap(px*2,px*2);pm.fill(Qt.GlobalColor.transparent)
        p=QPainter(pm);QSvgRenderer(QByteArray(svg)).render(p);p.end();pm.setDevicePixelRatio(2)
        ICON_CACHE[key]=QIcon(pm)
    return ICON_CACHE[key]

def mono(s,size=13):return label(s,"",font("Consolas",size))
def label(s,obj="",f=None):
    l=QLabel(str(s));l.setObjectName(obj);l.setTextFormat(Qt.TextFormat.PlainText)
    if f:l.setFont(f)
    return l
def box(vertical=False,margins=(0,0,0,0),gap=0):
    w=QWidget();l=QVBoxLayout(w) if vertical else QHBoxLayout(w);l.setContentsMargins(*margins);l.setSpacing(gap);return w,l
def rule(vertical=False):
    w=QFrame();w.setObjectName("Line")
    if vertical:w.setFixedWidth(1)
    else:w.setFixedHeight(1)
    return w
class AtlasButton(QAbstractButton):
    """Native accessible push/toggle button with animated hover and consistent hit areas."""
    def __init__(self,text,role,glyph=None):
        super().__init__();self.role=role;self.glyph=glyph;self.setText(text);self.setAccessibleName(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor);self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True);self.light=.32
        self.hover=0.;self.animate=DisplayTween(self);self.animate.setDuration(145)
        self.animate.setEasingCurve(QEasingCurve.Type.OutCubic);self.animate.valueChanged.connect(self.blend)
        self.setSizePolicy(QSizePolicy.Policy.Preferred,QSizePolicy.Policy.Fixed)
    def blend(self,v):self.hover=float(v);self.update()
    def enterEvent(self,event):self.animate.stop();self.animate.setStartValue(self.hover);self.animate.setEndValue(1.);self.animate.start()
    def leaveEvent(self,event):self.animate.stop();self.animate.setStartValue(self.hover);self.animate.setEndValue(0.);self.animate.start()
    def mouseMoveEvent(self,event):
        self.light=max(.03,min(.97,event.position().x()/max(1,self.width())));self.update()
        super().mouseMoveEvent(event)
    def sizeHint(self):
        role=self.role;tx=self.fontMetrics().horizontalAdvance(self.text())
        if role=='Icon':return QSize(32,32)
        if role=='Layer' or role=='Switch':return QSize(170,35)
        w=tx+(23 if self.glyph else 0)+(31 if role in ('Primary','Secondary') else 20)
        return QSize(w,42 if role=='Pivot' else 34 if role in ('Primary','Secondary','Mode') else 31)
    def paintEvent(self,e):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        role=self.role;enabled=self.isEnabled();active=self.isChecked();rect=QRectF(self.rect()).adjusted(1,1,-1,-1)
        dx,dy=rect.center().x(),rect.center().y()
        dock=getattr(self.parentWidget(),"liquidGlass",False)
        if not enabled:style="muted"
        elif role=="Primary":style="ocean"
        elif dock:style="frost" if active else "rim"
        elif active and role not in ("Layer","Switch"):style="selected"
        elif role in ("Layer","Switch","Icon","TextButton","Pivot"):style="rim"
        else:style="pearl"
        ink="#f4fdff" if style=="ocean" else "#153c54" if active or role=="Action" else "#304856"
        if not enabled:ink="#718089"
        material(p,rect.adjusted(.5,.5,-.5,-1.7),min(11,rect.height()*.39),style,self.hover,self.light,self.isDown())
        if role in ('Layer','Switch'):
            self.paint_row(p,rect,ink)
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush);p.setPen(QPen(QColor("#3e7291"),1,Qt.PenStyle.DotLine));p.drawRoundedRect(rect.adjusted(2,2,-2,-3),8,8)
            p.end();return
        s=17 if role in ('Icon','Primary','Pivot') else 15
        ft=font("Microsoft YaHei UI",13,QFont.Weight.DemiBold if active or role=='Primary' else QFont.Weight.Normal)
        p.setFont(ft);tw=p.fontMetrics().horizontalAdvance(self.text());total=tw+(s+(6 if tw else 0) if self.glyph else 0)
        x=11 if role=='Action' else int(dx-total*.5);y=int(dy-s/2)+(1 if self.isDown() else 0)
        if self.glyph:
            icon(self.glyph,ink,s).paint(p,QRect(x,y,s,s));x+=s+(6 if tw else 0)
        p.setPen(QColor(ink));p.drawText(QRectF(x,0,tw+3,self.height()),Qt.AlignmentFlag.AlignVCenter|Qt.AlignmentFlag.AlignLeft,self.text())
        if self.hasFocus() and self.focusPolicy()!=Qt.FocusPolicy.NoFocus:
            p.setPen(QPen(QColor('#668baf'),1,Qt.PenStyle.DotLine));p.setBrush(Qt.BrushStyle.NoBrush);p.drawRoundedRect(rect.adjusted(1,1,-1,-1),6,6)
        p.end()
    def paint_row(self,p,r,ink):pass

class LayerRow(AtlasButton):
    def __init__(self,key,color):
        super().__init__('组分 '+key,'Layer');self.key=key;self.col=color;self.count=0;self.setCheckable(True);self.setChecked(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
    def paint_row(self,p,r,ink):
        w=self.width();y=r.center().y();on=self.isChecked();col=QColor(self.col);tint=QColor(col);tint.setAlpha(26)
        p.setPen(Qt.PenStyle.NoPen);p.setBrush(tint);p.drawRoundedRect(QRectF(7,y-10,22,20),5,5)
        p.setPen(col);p.setFont(font("Consolas",13,QFont.Weight.DemiBold));p.drawText(QRectF(7,y-10,22,20),Qt.AlignmentFlag.AlignCenter,self.key)
        p.setPen(QColor('#293b43' if on else '#909a95'));p.setFont(font("Microsoft YaHei UI",13));p.drawText(QRectF(36,0,w-100,self.height()),Qt.AlignmentFlag.AlignVCenter,self.text())
        p.setPen(QColor('#75817d'));p.setFont(font("Microsoft YaHei UI",11));p.drawText(QRectF(w-84,0,48,self.height()),Qt.AlignmentFlag.AlignVCenter|Qt.AlignmentFlag.AlignRight,f"{self.count} 条链")
        icon('Eye' if on else 'EyeOff','#5c747c' if on else '#97a49e',16).paint(p,QRect(w-22,int(y)-8,16,16))

class SwitchRow(AtlasButton):
    def __init__(self,text):
        super().__init__(text,'Switch');self.setCheckable(True);self.pos=0.
        self.toggle_anim=DisplayTween(self);self.toggle_anim.setDuration(165);self.toggle_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggle_anim.valueChanged.connect(self.slide);self.toggled.connect(self.start_slide)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
    def start_slide(self,on):self.toggle_anim.stop();self.toggle_anim.setStartValue(self.pos);self.toggle_anim.setEndValue(float(on));self.toggle_anim.start()
    def slide(self,v):self.pos=float(v);self.update()
    def paint_row(self,p,r,ink):
        y=r.center().y();x=self.width()-34
        p.setPen(QColor('#48575b' if self.isEnabled() else '#909992'));p.setFont(font('Microsoft YaHei UI',12));p.drawText(QRectF(10,0,x-12,self.height()),Qt.AlignmentFlag.AlignVCenter,self.text())
        p.setPen(QPen(QColor('#b1bdb7' if self.pos<.5 else '#547cab'),.8))
        p.setBrush(QColor('#edf0e9' if self.pos<.5 else '#6488ae'));p.drawRoundedRect(QRectF(x,y-7,29,14),7,7)
        p.setPen(Qt.PenStyle.NoPen);p.setBrush(QColor('#899791' if self.pos<.5 else '#ffffff'));p.drawEllipse(QPointF(x+7+self.pos*15,y),4.5,4.5)

def button(text,fn,shape="TextButton",glyph=None,color="#26373a"):
    b=AtlasButton(text,shape,glyph);b.clicked.connect(lambda checked=False:fn());return b
def tool(glyph,tip,fn):
    b=AtlasButton('',"Icon",glyph);b.setFixedSize(33,32);b.setToolTip(tip);b.setAccessibleName(tip)
    b.clicked.connect(lambda checked=False:fn());return b

class Selector(QComboBox):
    def paintEvent(self,e):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);r=QRectF(self.rect()).adjusted(.7,.7,-.7,-.7)
        material(p,r.adjusted(.6,.3,-.6,-1.6),9,"selected" if self.hasFocus() else "pearl" if self.isEnabled() else "muted")
        p.setPen(QColor('#354952' if self.isEnabled() else '#9aa59e'));p.setFont(font('Microsoft YaHei UI',12))
        text=p.fontMetrics().elidedText(self.currentText(),Qt.TextElideMode.ElideRight,max(0,self.width()-31))
        p.drawText(QRectF(9,0,self.width()-30,self.height()),Qt.AlignmentFlag.AlignVCenter,text)
        cx,cy=self.width()-14,self.height()/2;p.setPen(QPen(QColor('#6e807e'),1.3));p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(QPolygonF([QPointF(cx-3,cy-1.5),QPointF(cx,cy+1.5),QPointF(cx+3,cy-1.5)]));p.end()
def combo():
    c=Selector();c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(4);c.setCursor(Qt.CursorShape.PointingHandCursor);return c
def table(headers):
    t=QTableWidget(0,len(headers));t.setHorizontalHeaderLabels(headers);t.setShowGrid(False);t.verticalHeader().hide()
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);t.horizontalHeader().setStretchLastSection(True)
    t.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection);t.verticalHeader().setDefaultSectionSize(36)
    t.setAlternatingRowColors(False);return t
def rows(t,records):
    selected=t.currentIndex().row();scroll=t.verticalScrollBar().value();t.setUpdatesEnabled(False);t.setRowCount(len(records))
    for i,rec in enumerate(records):
        for j,v in enumerate(rec):t.setItem(i,j,QTableWidgetItem(str(v if v is not None else "—")))
    if 0<=selected<len(records):t.selectRow(selected)
    t.verticalScrollBar().setValue(scroll);t.setUpdatesEnabled(True)
def number(v,d=3):
    try:return f"{float(v):.{d}f}"
    except (ValueError,TypeError):return "—"

class Mark(QWidget):
    def __init__(self):
        super().__init__();self.setFixedSize(44,45);self.mark=QIcon(str(ROOT/"assets/studio.ico"))
    def paintEvent(self,event):
        p=QPainter(self);self.mark.paint(p,QRect(3,3,38,38));p.end()

class Sequence(QAbstractScrollArea):
    activated=Signal(object)
    def __init__(self):
        super().__init__();self.rs=[];self.group='A';self.core=set();self.selected=None;self.step=17
        self.setFrameShape(QFrame.Shape.NoFrame);self.setFixedHeight(65);self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff);self.setMouseTracking(True)
        self.horizontalScrollBar().valueChanged.connect(lambda _:self.viewport().update())
    def data(self,rs,group,core=()):
        self.rs=rs;self.group=group;self.core=set(map(str,core));self.selected=None;self.horizontalScrollBar().setValue(0);self.range_()
    def range_(self):self.horizontalScrollBar().setRange(0,max(0,len(self.rs)*self.step+8-self.viewport().width()));self.viewport().update()
    def resizeEvent(self,e):super().resizeEvent(e);self.range_()
    def select(self,r):
        self.selected=r
        if r:
            idx=next((i for i,v in enumerate(self.rs) if v is r),-1)
            if idx>=0:
                x=idx*self.step;bar=self.horizontalScrollBar()
                if not bar.value()<=x<bar.value()+self.viewport().width()-15:bar.setValue(max(0,x-self.viewport().width()//2))
        self.viewport().update()
    def mousePressEvent(self,e):
        i=int((e.position().x()+self.horizontalScrollBar().value())//self.step)
        if 0<=i<len(self.rs):self.activated.emit(self.rs[i])
    def wheelEvent(self,e):self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-round(e.angleDelta().y()*.6));e.accept()
    def paintEvent(self,e):
        p=QPainter(self.viewport());p.fillRect(self.viewport().rect(),QColor("#eff5f7"))
        offset=self.horizontalScrollBar().value();start=max(0,offset//self.step)
        for i in range(start,min(len(self.rs),start+self.viewport().width()//self.step+2)):
            r=self.rs[i];x=i*self.step-offset
            if i%10==0:
                p.setPen(QColor("#737b76"));p.setFont(font("Consolas",10));p.drawText(x+3,13,str(r['index']))
                p.drawLine(x+3,16,x+3,19)
            if self.selected is r:p.fillRect(x,21,self.step-1,23,QColor("#233440"))
            elif r['index'] in self.core:p.fillRect(x,22,self.step-1,21,QColor("#e5e8dd"))
            p.setPen(QColor("white" if self.selected is r else BLUE if self.group=="A" else ORANGE))
            p.setFont(font("Consolas",16));p.drawText(x+3,38,AA.get(r["name"],"X"))
        p.end()

STYLE="""
QWidget {color:#243f50;font-family:"Microsoft YaHei UI","Segoe UI";font-size:13px;}
QMainWindow,QDialog {background:#e4edf1;} QScrollArea,QScrollArea > QWidget > QWidget,QStackedWidget,QTabWidget::pane {background:transparent;border:0;}
QLabel#Muted {color:#526976;font-size:12px;} QLabel#Section {font-size:14px;font-weight:650;color:#1b3747;}
QLabel#Caption {font-size:11px;color:#536974;} QLabel#SectionTitle {font-size:23px;font-weight:650;}
QLabel#Status {font-size:11px;color:#385461;} QFrame#Line {background:rgba(103,139,158,55);border:0;}
QPushButton,QToolButton,QTabBar::tab {color:#314d5d;background:qlineargradient(x1:0,y1:0,x2:.18,y2:1,stop:0 #fcffff, stop:.45 #edf6fa, stop:1 #d4e4ec);border:1px solid #b6ced8;border-top-color:white;border-radius:9px;padding:6px 12px;}
QPushButton:hover,QToolButton:hover,QTabBar::tab:hover{background:#e6f7fa;}
QPushButton:pressed,QToolButton:pressed,QTabBar::tab:selected{background:qlineargradient(x1:0,y1:0,x2:.15,y2:1,stop:0 #e7fbff,stop:1 #bbdce9);border-color:#94b7c6;color:#174d63;}
QPushButton:disabled,QToolButton:disabled{color:#82959c;}
QTabBar::tab {margin:2px 4px 6px 0;padding:7px 16px;}
QComboBox {border:0;background:transparent;min-height:27px;padding:1px 7px;} QComboBox::drop-down{width:22px;border:0;}
QComboBox QAbstractItemView,QMenu {background:#f3f9fb;selection-background-color:#c5e1eb;selection-color:#193d50;outline:0;border:1px solid #b6ced8;}
QCheckBox {spacing:8px;} QCheckBox::indicator{width:15px;height:15px;border:1px solid #9fb5c0;border-radius:5px;background:#f4fcff;}
QCheckBox::indicator:checked{background:#287087;border:3px solid #c4e4ec;}
QSpinBox,QLineEdit,QPlainTextEdit {background:rgba(247,252,255,190);border:1px solid #bacfd9;border-top-color:#fcffff;border-radius:8px;padding:6px;selection-background-color:#b3d7ea;}
QSpinBox::up-button,QSpinBox::down-button{width:17px;background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #f6ffff,stop:1 #cde0e8);border:1px solid #bdced9;border-radius:3px;}
QTableWidget,QListWidget {border:1px solid #c5d9e1;border-radius:10px;background:rgba(245,250,252,175);gridline-color:#d6e3e9;selection-background-color:#c8e0ed;selection-color:#123649;outline:0;}
QTableWidget::item,QListWidget::item{padding:4px 8px;border-bottom:1px solid #dce7ec;}
QHeaderView::section {border:0;border-bottom:1px solid #c5d7e1;background:#e6f1f4;color:#45616f;padding:8px;}
QSplitter::handle{background:transparent;} QTabWidget::tab-bar{left:2px;}
QScrollBar:horizontal{height:7px;background:transparent;} QScrollBar:vertical{width:7px;background:transparent;} QScrollBar::handle{background:#a9bfc9;border-radius:3px;min-width:16px;min-height:16px;} QScrollBar::add-line,QScrollBar::sub-line{width:0;height:0;}
QStatusBar{background:#e4edf1;color:#46616e;border:0;} QStatusBar::item{border:0;}
QToolTip{background:#213d4d;color:white;border:0;padding:4px 7px;}
"""
