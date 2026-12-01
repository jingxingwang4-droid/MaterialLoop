"""Coordinate-driven transitions and native, backdrop-sampling glass surfaces."""
import time
import numpy as np
from scipy.ndimage import gaussian_filter
from display_tween import DisplayTween,interval
from PySide6.QtCore import Qt, QPointF, QRectF, QLineF, QTimer, QVariantAnimation, QEasingCurve, QEvent
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QLinearGradient, QPainterPath
from PySide6.QtWidgets import QWidget, QHBoxLayout, QAbstractButton


def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def sample_shape(points,groups,n=1750):
    """Depth-bearing normalized positions, sorted by component and polar angle."""
    if not len(points):return np.empty((0,4))
    ids=np.linspace(0,len(points)-1,min(len(points),3*n),dtype=np.intp)
    xyz,grp=points[ids],np.asarray(groups)[ids]
    angle=np.arctan2(xyz[:,1],xyz[:,0])
    order=np.lexsort((xyz[:,2],angle,grp))
    ids=order[np.linspace(0,len(order)-1,n,dtype=np.intp)]
    return np.column_stack((xyz[ids],grp[ids]))


class CloudMotion:
    def __init__(self,owner,redraw):
        self.redraw=redraw
        self.timer=QTimer(owner);self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(16);self.timer.timeout.connect(self.tick)
        self.active=False;self.progress=1.;self.initial_alpha=0.;self.old_frame=QImage();self.serial=0
        self.from_shape=self.to_shape=np.empty((0,4))
        self.revision=0;self.displacement=np.empty((0,3));self.seed=np.empty(0)
        self.last_frame=np.empty((0,4));self._pens={}

    def begin(self,source,target=None,frame=None,detail=False):
        self.initial_alpha=self.opacity() if self.active else 0.
        if self.active and len(self.from_shape):source=self.positions()
        if not len(source) and (target is None or not len(target)):return
        if not len(source):
            source=target.copy();source[:,:3]*=1.42
        self.from_shape=source.copy()
        self.to_shape=source.copy() if target is None or not len(target) else target.copy()
        self.pending=target is None
        self.detail=detail
        self.old_frame=frame if frame is not None else QImage()
        self.active=True;self.serial+=1;self.progress=0.
        self.start=time.perf_counter();self.resume=None;self.last_frame=np.empty((0,4))
        self.duration=.44 if detail else .90
        rng=np.random.default_rng(174)
        self.noise=rng.normal(size=(len(source),3));self.seed=rng.random(len(source))
        self.prepare_path()
        self.timer.setInterval(interval(self.timer.parent()))
        self.timer.start();self.redraw()

    def target(self,shape):
        if not self.active:return
        if len(shape):self.to_shape=shape;self.prepare_path()
        self.pending=False
        if self.progress>=.425:self.resume=time.perf_counter()

    def prepare_path(self):
        src,dst=self.from_shape,self.to_shape
        vector=src[:,:3]+dst[:,:3]
        vector[:,0]+=.13*np.sin(9*src[:,1])
        vector/=np.maximum(.07,np.linalg.norm(vector,axis=1,keepdims=True))
        tangent=np.column_stack((-vector[:,1],vector[:,0],vector[:,2]*.35))
        amp=.046 if self.detail else .155
        self.displacement=(vector*.78+tangent*(.26+.64*self.seed[:,None])+self.noise*.25)*amp
        self.revision+=1

    def positions(self):
        ease=smooth((self.progress-.19*self.seed)/.81)
        src,dst=self.from_shape,self.to_shape
        xyz=src[:,:3]+(dst[:,:3]-src[:,:3])*ease[:,None]+np.sin(np.pi*ease)[:,None]*self.displacement
        if self.pending and self.progress>=.425:
            phase=(time.perf_counter()-self.start)*3+self.seed*10
            xyz+=np.sin(phase)[:,None]*self.displacement*.042
        return np.column_stack((xyz,np.where(ease<.5,src[:,3],dst[:,3])))

    def tick(self):
        now=time.perf_counter()
        if self.resume is not None:t=.43+(now-self.resume)/self.duration
        else:t=(now-self.start)/self.duration
        if self.pending:t=min(.43,t)
        self.progress=float(np.clip(t,0,1))
        if self.progress>=1:self.stop()
        self.redraw()

    def stop(self):
        self.timer.stop();self.active=False;self.progress=1.;self.old_frame=QImage();self.last_frame=np.empty((0,4))

    def opacity(self):
        reveal=float(smooth(self.progress/.16))
        return (self.initial_alpha*(1-reveal)+reveal)*(1.-float(smooth((self.progress-.75)/.25)))

    def geometry_opacity(self):
        if not self.active or self.detail:return 1.
        return float(smooth((self.progress-.43)/.48))

    def draw(self,p,rect):
        if not self.active:return
        t=self.progress;w,h=rect.width(),rect.height()
        if not self.old_frame.isNull() and not self.detail and t<.39:
            p.save();p.setOpacity(float(1.-smooth(t/.39)));p.drawImage(QRectF(rect),self.old_frame);p.restore()
        if not len(self.from_shape):return
        alpha=self.opacity()
        if alpha<.01:return
        cloud=self.positions();size=min(w,h)
        x=rect.x()+w*.5+cloud[:,0]*size;y=rect.y()+h*.5+cloud[:,1]*size
        layer=np.clip(((cloud[:,2]+.6)*2.55).astype(int),0,2)
        p.save();p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for group,color in enumerate(("#83bbff","#ffaf78","#8cd9d8")):
            for level in range(3):
                mask=(cloud[:,3]==group)&(layer==level)
                if not mask.any():continue
                c=QColor(color);c.setAlpha(round(alpha*(100+level*61)))
                p.setPen(QPen(c,1.1+level*.81,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
                p.drawPointsNp(x[mask],y[mask])
        p.restore()


class GlassPanel(QWidget):
    """A native toolbar sampling the rendered 3D framebuffer underneath its bounds."""
    liquidGlass=True
    def __init__(self,atlas,margins):
        super().__init__(atlas);self.atlas=atlas;self.texture=QImage();self.pill=QRectF()
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground);self.setMouseTracking(True)
        self.layout_=QHBoxLayout(self);self.layout_.setContentsMargins(*margins);self.layout_.setSpacing(2)
        self.tween=DisplayTween(self);self.tween.setDuration(240);self.tween.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.tween.valueChanged.connect(self.slide)
        self.light=.27;self.active_button=None

    def slide(self,value):
        self.pill=QRectF(value);self.update()

    def mark(self,button,animate=True):
        self.active_button=button
        end=QRectF(button.geometry()).adjusted(1,1,-1,-1)
        self.tween.stop()
        if not animate or self.pill.isEmpty():self.slide(end);return
        self.tween.setStartValue(self.pill);self.tween.setEndValue(end);self.tween.start()

    def sample(self,rgb,scale_x,scale_y):
        w,h=self.width(),self.height()
        if w<5 or h<5:return
        y,x=np.mgrid[:h,:w]
        radius=min(18,h*.46)
        qx=np.abs(x-w*.5)-(w*.5-radius-2);qy=np.abs(y-h*.5)-(h*.5-radius-2)
        sdf=np.hypot(np.maximum(qx,0),np.maximum(qy,0))+np.minimum(np.maximum(qx,qy),0)-radius
        ny,nx=np.gradient(sdf);rim=np.exp(-np.maximum(-sdf,0)/4.2)
        xx=(self.x()+x-nx*rim*8)*scale_x
        yy=(self.y()+y-ny*rim*8)*scale_y
        gx=np.clip(np.rint(xx).astype(int),0,rgb.shape[1]-1)
        gy=np.clip(np.rint(yy).astype(int),0,rgb.shape[0]-1)
        warped=rgb[gy,gx,:].astype(np.float32)
        for channel,delta in ((0,1.1),(2,-1.1)):
            ix=np.clip(np.rint(xx+nx*delta*rim*scale_x).astype(int),0,rgb.shape[1]-1)
            warped[:,:,channel]=rgb[gy,ix,channel]
        soft=gaussian_filter(warped,(1.05,1.05,0))
        tint=np.array([238,249,255],np.float32)
        data=np.ascontiguousarray(np.clip(soft*.48+tint*.52+rim[:,:,None]*4,0,255).astype(np.uint8))
        self.texture=QImage(data.data,w,h,data.strides[0],QImage.Format.Format_RGB888).copy()
        self.update()

    def mouseMoveEvent(self,event):
        self.light=float(np.clip(event.position().x()/max(1,self.width()),.04,.96));self.update()
        super().mouseMoveEvent(event)

    def track_controls(self):
        for child in self.findChildren(QAbstractButton):
            child.setMouseTracking(True);child.installEventFilter(self)

    def eventFilter(self,watched,event):
        if event.type()==QEvent.Type.MouseMove:
            self.light=float(np.clip((watched.x()+event.position().x())/max(1,self.width()),.04,.96));self.update()
        return False

    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect=QRectF(self.rect()).adjusted(3,2,-3,-4);r=min(19,rect.height()*.47)
        p.setPen(Qt.PenStyle.NoPen)
        for dy,alpha in ((2.8,24),(1.6,27),(.6,24)):
            p.setBrush(QColor(43,75,102,alpha));p.drawRoundedRect(rect.translated(0,dy),r,r)
        clip=QPainterPath();clip.addRoundedRect(rect,r,r);p.save();p.setClipPath(clip)
        if self.texture.isNull():p.fillRect(rect,QColor("#d5e6f2"))
        else:p.drawImage(QPointF(0,0),self.texture)
        wash=QLinearGradient(rect.topLeft(),rect.bottomRight())
        wash.setColorAt(0,QColor(255,255,255,141));wash.setColorAt(.41,QColor(233,248,255,72))
        wash.setColorAt(.74,QColor(204,219,253,76));wash.setColorAt(1,QColor(247,254,255,126))
        p.fillRect(rect,wash)
        if not self.pill.isEmpty():
            fill=QLinearGradient(self.pill.topLeft(),self.pill.bottomLeft())
            fill.setColorAt(0,QColor(255,255,255,234));fill.setColorAt(1,QColor(244,251,255,178))
            p.setBrush(fill);p.setPen(QPen(QColor(127,159,182,140),.85));p.drawRoundedRect(self.pill,13,13)
        p.restore();edge=QLinearGradient(rect.topLeft(),rect.bottomRight())
        edge.setColorAt(0,QColor(255,255,255,245));edge.setColorAt(.46,QColor(247,255,255,200))
        edge.setColorAt(.65,QColor(124,155,190,151));edge.setColorAt(1,QColor(255,255,255,236))
        p.setBrush(Qt.BrushStyle.NoBrush);p.setPen(QPen(edge,1.4));p.drawRoundedRect(rect,r,r)
        shine=QLinearGradient(rect.topLeft(),rect.topRight())
        for pos,alpha in ((0,15),(max(.01,self.light-.15),28),(self.light,225),(min(.99,self.light+.17),35),(1,10)):
            shine.setColorAt(pos,QColor(255,255,255,alpha))
        p.setPen(QPen(shine,1.15));p.drawLine(QPointF(rect.left()+r,rect.top()+1),QPointF(rect.right()-r,rect.top()+1))
        p.end()


class PageParticles(QWidget):
    """A short, non-interactive transition on the header of non-3D pages."""
    def __init__(self,parent):
        super().__init__(parent);self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground);self.hide()
        self.anim=DisplayTween(self);self.anim.setDuration(460);self.anim.setStartValue(0.);self.anim.setEndValue(1.)
        self.anim.valueChanged.connect(self.frame);self.anim.finished.connect(self.hide);self.t=0.
        self.seed=np.random.default_rng(624).random((92,3))
    def play(self):
        self.setGeometry(0,0,self.parent().width(),93);self.show();self.raise_();self.anim.stop();self.anim.start()
    def frame(self,t):self.t=float(t);self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing)
        t=self.t;amplitude=np.sin(np.pi*t)
        for a,b,c in self.seed:
            x=self.width()*(.28+.58*a)+(t-.5)*90
            y=13+np.sin(a*8+t*4)*6+(b-.5)*44*amplitude
            col=QColor("#668dc8" if c>.26 else "#ce885c");col.setAlpha(int(160*amplitude*(.3+.7*c)))
            p.setPen(QPen(col,1+c));p.drawPoint(QPointF(x,y))
        p.end()
