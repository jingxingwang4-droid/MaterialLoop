import math
import time
import numpy as np
from scipy.spatial.transform import Rotation
from PySide6.QtCore import Qt,QPointF,QRectF,QTimer,Signal,QVariantAnimation,QEasingCurve
from PySide6.QtGui import QColor,QPainter,QPen,QFont,QVector3D,QVector2D,QPolygonF,QImage,QRadialGradient,QLinearGradient
from PySide6.QtGui import QPainterPath
from PySide6.QtWidgets import QWidget
from PySide6.QtOpenGL import QOpenGLBuffer,QOpenGLShader,QOpenGLShaderProgram,QOpenGLVertexArrayObject
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtOpenGL import QOpenGLFramebufferObject
from particle_pass import ParticlePass,VERTEX as PARTICLE_VERTEX,FRAGMENT as PARTICLE_FRAGMENT

from molecule import GROUPS,unit
from visual_effects import CloudMotion,sample_shape,smooth

PAPER="#142437"; INK="#e9f5ff"; BLUE="#245bc2"; ORANGE="#d75b37"
VS="""#version 130
in vec3 pos; in vec3 normal; in vec3 meta; in vec2 corner;
uniform vec3 cen,rightV,upV,eyeV; uniform vec2 sizeV,offsetV;
uniform float scaleV,rangeV,dpr; uniform int mode;
out vec3 N; out vec3 M;out vec2 disk;
void main(){
  vec3 p=pos-cen;
  vec2 pix=offsetV+vec2(dot(p,rightV),-dot(p,upV))*scaleV;
  disk=corner;
  if(mode==2){float diameter=max(2./dpr,(meta.z>2.5?1.05:.87)*scaleV);pix+=corner*diameter*.5;}
  gl_Position=vec4(pix.x*2./sizeV.x-1.,1.-pix.y*2./sizeV.y,-dot(p,eyeV)/rangeV,1.);
  N=vec3(dot(normal,rightV),dot(normal,upV),dot(normal,eyeV));M=meta;
  gl_PointSize=max(2.,(meta.z>2.5?1.05:.87)*scaleV*dpr);
}"""
FS="""#version 130
in vec3 N;in vec3 M;in vec2 disk;out vec4 frag;
uniform int mode;uniform vec3 enabledGroups;uniform float solid;
void main(){
 if(solid<.999 && (solid<.001 || fract(sin(dot(floor(gl_FragCoord.xy/2.),vec2(17.1,71.7)))*4289.13)>solid))discard;
 int group=int(M.x+.5);
 if(mode!=5 && enabledGroups[group]<.5)discard;
 vec3 base=group==0?vec3(.28,.58,.96):group==1?vec3(.98,.53,.32):vec3(.55,.73,.76);
 if(mode==5){frag=vec4(.56,.90,.74,1.);return;}
 if(mode==4){frag=vec4(base*.63,1.);return;}
 vec3 n=normalize(N);
 if(mode==2){
   vec2 p=disk; float d=dot(p,p);if(d>1.)discard;n=vec3(p.x,-p.y,sqrt(1.-d));
   if(M.z>.5 && M.z<1.5)base=mix(base,vec3(.49,.61,.85),.39);
   if(M.z>1.5 && M.z<2.5)base=mix(base,vec3(.83,.28,.18),.5);
   if(M.z>2.5)base=vec3(.92,.71,.30);
 }else if(mode==1 && n.z<0.)n=-n;
 float key=clamp(dot(n,normalize(vec3(-.48,.70,.75))),0.,1.);
 float bounce=max(0.,dot(n,normalize(vec3(.76,.10,-.12))));
 float ao=(mode<=1?M.y:1.);
 vec3 shaded=base*(.55+.54*key+.095*bounce)*ao;
 shaded+=vec3(.095,.078,.055)*pow(key,2.5);
 float edge=1.-smoothstep(.035,.39,abs(n.z));shaded=mix(shaded,base*.34,edge*.43);
 shaded+=vec3(.085,.09,.10)*pow(max(0.,dot(reflect(-normalize(vec3(-.48,.70,.75)),n),vec3(0,0,1))),22.)*.37;
 shaded+=vec3(.065,.112,.14)*pow(1.-abs(n.z),3.)*(.35+.65*max(0.,n.y));
 frag=vec4(shaded,1.);
}"""
BGVS="""#version 130
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0.,1.);}"""
BGFS="""#version 130
out vec4 frag;uniform vec2 viewport,weights;uniform float pixelRatio;
uniform sampler2D oldScene,newScene;
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.54);}
void main(){
 vec2 uv=gl_FragCoord.xy/viewport;
 vec3 c=mix(vec3(.047,.095,.151),vec3(.087,.103,.174),smoothstep(.05,.96,uv.x));
 float halo=exp(-3.1*dot((uv-vec2(.49,.61))*vec2(1.45,1.),(uv-vec2(.49,.61))*vec2(1.45,1.)));
 c=mix(c,vec3(.113,.192,.251),halo*.89);
 float tide=.018*exp(-pow((uv.y-.17-.10*sin(uv.x*5.5))*7.,2.));
 c+=vec3(.32,.78,1.)*tide;
 float grain=(hash(floor(gl_FragCoord.xy))-.5)*.008;
 vec2 grid=abs(mod(gl_FragCoord.xy/pixelRatio+14.,28.)-14.);
 float dotgrid=1.-smoothstep(.36,1.18,length(grid));c+=vec3(grain)+.015*dotgrid;
 vec4 old=texture(oldScene,uv), latest=texture(newScene,uv);
 c=mix(c,old.rgb,old.a*weights.x);
 c=mix(c,latest.rgb,latest.a*weights.y);
 frag=vec4(c,1.);
}"""


def shader(v,f):
    from PySide6.QtOpenGL import QOpenGLShader as S
    p=QOpenGLShaderProgram()
    if not p.addShaderFromSourceCode(S.ShaderTypeBit.Vertex,v) or not p.addShaderFromSourceCode(S.ShaderTypeBit.Fragment,f):
        raise RuntimeError(p.log())
    for i,key in enumerate(("pos","normal","meta","corner")):
        p.bindAttributeLocation(key,i)
    if not p.link():
        raise RuntimeError(p.log())
    return p


class NativeGL(QOpenGLWidget):
    def __init__(self,atlas):
        super().__init__(atlas);self.atlas=atlas;self.ready=False;self.failure="";self.buffers={};self.current_data=None
        self.scene=None;self.previous=None;self.previous_weight=1.;self.scene_key=None;self.presented_pose=None
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def initializeGL(self):
        try:
            self.fun=self.context().functions()
            self.vao=QOpenGLVertexArrayObject(self);self.vao.create();self.vao.bind()
            self.program=shader(VS,FS);self.background=shader(BGVS,BGFS)
            self.particles=ParticlePass(shader(PARTICLE_VERTEX,PARTICLE_FRAGMENT))
            self.vao.release();self.ready=True
            self.context().aboutToBeDestroyed.connect(self.release_gl)
        except Exception as exc:self.failure=str(exc);self.ready=False

    def release_gl(self):
        self.makeCurrent()
        for buf,_ in self.buffers.values():buf.destroy()
        self.buffers.clear();self.current_data=None;self.ready=False;self.scene=None;self.previous=None;self.scene_key=None
        if hasattr(self,'particles'):self.particles.buffer.destroy()
        if hasattr(self,'vao'):self.vao.destroy()
        self.doneCurrent()

    def mesh(self,key,array):
        if len(array)==0:return
        points=key=='balls'
        if points:key='atom-disks'
        if key not in self.buffers:
            if points:
                corners=np.array([[-1,-1],[1,-1],[1,1],[-1,-1],[1,1],[-1,1]],np.float32)
                array=np.column_stack((np.repeat(array,6,axis=0),np.tile(corners,(len(array),1))))
            buf=QOpenGLBuffer();buf.create();buf.bind();raw=np.ascontiguousarray(array,dtype=np.float32).tobytes()
            buf.allocate(raw,len(raw));self.buffers[key]=(buf,len(array))
        buf,n=self.buffers[key];buf.bind();p=self.program
        for i in range(3):
            p.enableAttributeArray(i);p.setAttributeBuffer(i,0x1406,i*12,3,44 if points else 36)
        if points:
            p.enableAttributeArray(3);p.setAttributeBuffer(3,0x1406,36,2,44)
        primitive=0x0001 if key in ("bonds","contact") else 0x0004
        self.fun.glDrawArrays(primitive,0,n)
        for i in range(4):p.disableAttributeArray(i)
        buf.release()

    def remember(self):
        if not self.ready or self.scene is None:return
        motion=self.atlas.motion
        if motion.active and not motion.detail:
            old=self.previous_weight*(1.-float(smooth(motion.progress/.41))) if self.previous is not None else 0.
            new=motion.geometry_opacity()
            if new>=old:self.previous=self.scene;self.previous_weight=new
            else:self.previous_weight=old
        else:self.previous=self.scene;self.previous_weight=1.

    def paintGL(self):
        if not self.ready:return
        a=self.atlas;f=self.fun;dpr=self.devicePixelRatioF()
        w,h=max(1,self.width()),max(1,self.height());pw,ph=round(w*dpr),round(h*dpr)
        f.glViewport(0,0,pw,ph);self.vao.bind()
        if a.model is not None:
            key=(id(a.model),a.mode,tuple(a.visible),a.contacts,a.matrix.tobytes(),a.center.tobytes(),
                 a.pan.tobytes(),a.zoom_factor,w,h,dpr)
            if self.scene_key!=key:
                if self.scene is None or self.scene is self.previous or self.scene.width()!=pw or self.scene.height()!=ph:
                    self.scene=QOpenGLFramebufferObject(pw,ph,QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
                self.scene.bind();f.glClearColor(0,0,0,0);f.glClear(0x4100)
                self.draw_geometry(w,h,dpr)
                f.glBindFramebuffer(0x8D40,self.defaultFramebufferObject());self.vao.bind()
                self.scene_key=key
        if not a.motion.active:self.previous=None
        f.glDisable(0x0B71);f.glDisable(0x0BE2)
        p=self.background;p.bind()
        p.setUniformValue("viewport",QVector2D(pw,ph));f.glUniform1f(p.uniformLocation("pixelRatio"),dpr)
        old_weight=0.;new_weight=1.
        if a.motion.active and not a.motion.detail:
            old_weight=self.previous_weight*(1.-float(smooth(a.motion.progress/.41)))
            new_weight=a.motion.geometry_opacity()
        if self.previous is None:old_weight=0.
        if self.scene is None:new_weight=0.
        p.setUniformValue("weights",QVector2D(old_weight,new_weight))
        for i,(name,surface) in enumerate((("oldScene",self.previous),("newScene",self.scene))):
            f.glActiveTexture(0x84C0+i);f.glBindTexture(0x0DE1,surface.texture() if surface else 0)
            f.glUniform1i(p.uniformLocation(name),i)
        f.glDrawArrays(0x0004,0,3);p.release()
        for i in (1,0):f.glActiveTexture(0x84C0+i);f.glBindTexture(0x0DE1,0)
        self.particles.draw(f,a.motion,w,h);self.vao.release()
        self.presented_pose=(a.motion.revision,a.motion.progress) if a.motion.active else None

    def draw_geometry(self,w,h,dpr):
        a=self.atlas;f=self.fun;p=self.program
        if a.model is not self.current_data:
            for buf,_ in self.buffers.values():buf.destroy()
            self.buffers.clear();self.current_data=a.model
        f.glEnable(0x0B71);f.glEnable(0x8642);p.bind()
        for k,v in [('cen',a.center),('rightV',a.matrix[0]),('upV',a.matrix[1]),('eyeV',a.matrix[2]),('enabledGroups',a.visible)]:
            p.setUniformValue(p.uniformLocation(k),QVector3D(*[float(x) for x in v]))
        p.setUniformValue(p.uniformLocation('sizeV'),QVector2D(w,h));p.setUniformValue(p.uniformLocation('offsetV'),QVector2D(*a.offset()))
        for k,v in [('dpr',dpr),('scaleV',a.scale()),('rangeV',a.model.radius*3),('solid',1.)]:
            f.glUniform1f(p.uniformLocation(k),float(v))
        mode={'surface':0,'hybrid':0,'ribbon':1,'balls':2}[a.mode]
        if a.mode=='balls':
            f.glUniform1i(p.uniformLocation('mode'),4);self.mesh('bonds',a.model.bonds)
        f.glUniform1i(p.uniformLocation('mode'),mode)
        if a.mode=='hybrid':
            loc=p.uniformLocation('enabledGroups')
            p.setUniformValue(loc,QVector3D(0,float(a.visible[1]),float(a.visible[2])));self.mesh('surface',a.model.surface)
            f.glUniform1i(p.uniformLocation('mode'),1);p.setUniformValue(loc,QVector3D(float(a.visible[0]),0,0));self.mesh('ribbon',a.model.ribbon)
        else:self.mesh(a.mode,{'surface':a.model.surface,'ribbon':a.model.ribbon,'balls':a.model.atoms}[a.mode])
        f.glDisable(0x0BE2)
        if a.contacts and all(a.visible[:2]) and a.model.contact_count:
            f.glDisable(0x0B71);f.glUniform1i(p.uniformLocation('mode'),5);self.mesh('contact',a.model.contact)
        p.release()


def font(family,px,weight=QFont.Weight.Normal,italic=False):
    f=QFont(family);f.setPixelSize(px);f.setWeight(weight);f.setItalic(italic);return f


class Overlay(QWidget):
    def __init__(self,atlas):
        super().__init__(atlas);self.atlas=atlas
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)

    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.RenderHint.Antialiasing);self.atlas.paint_hud(p);p.end()


class AtlasView(QWidget):
    picked=Signal(object); cameraChanged=Signal()
    def __init__(self,parent=None):
        super().__init__(parent);self.setMinimumSize(360,300)
        self.model=None;self.mode="hybrid";self.visible=[True]*3;self.contacts=False;self.labels=True
        self.auto=False;self.selected=None;self.loading="正在读取项目坐标";self.scope_label=""
        self.matrix=np.eye(3);self.center=np.zeros(3);self.zoom_factor=1.;self.pan=np.zeros(2);self.track=None;self.soft_key=None;self.soft_image=QImage()
        self.gpu=NativeGL(self);self.hud=Overlay(self);self.hud.raise_()
        self.spin=QTimer(self);self.spin.setTimerType(Qt.TimerType.PreciseTimer);self.spin.setInterval(12);self.spin.timeout.connect(self.turn)
        self.motion=CloudMotion(self,self.animate_frame);self.last_hud_motion=False;self.last_turn=time.perf_counter()
        self.glass_timer=QTimer(self);self.glass_timer.setSingleShot(True);self.glass_timer.setInterval(88);self.glass_timer.timeout.connect(self.sample_glass)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def resizeEvent(self,event):
        self.gpu.setGeometry(self.rect());self.hud.setGeometry(self.rect())
        if hasattr(self,'mode_dock'):
            d=self.mode_dock;d.adjustSize();d.move((self.width()-d.width())//2,self.height()-d.height()-13);d.raise_()
            if d.active_button:d.mark(d.active_button,False)
        if hasattr(self,'nav_dock'):
            d=self.nav_dock;d.adjustSize();d.move(self.width()-d.width()-16,15);d.raise_()
        if hasattr(self,"glass_timer"):self.glass_timer.start()

    def animate_frame(self):
        if not self.isVisible():return
        self.gpu.update()
        if self.last_hud_motion!=self.motion.active or not self.gpu.ready:self.hud.update()
        self.last_hud_motion=self.motion.active
        if not self.motion.active:self.glass_timer.start()

    def redraw(self):
        if self.isVisible():
            self.gpu.update();self.hud.update()
            if not self.motion.active and not self.glass_timer.isActive():self.glass_timer.start()

    def sample_glass(self):
        if not self.isVisible() or not hasattr(self,"mode_dock") or self.motion.active or self.track is not None:return
        if self.gpu.ready:
            frame=self.gpu.grabFramebuffer()
        else:
            frame=QImage(max(1,self.width()),max(1,self.height()),QImage.Format.Format_RGB32)
            painter=QPainter(frame);self.paint_sky(painter)
            if self.model:painter.drawImage(QPointF(0,0),self.software_layer())
            painter.end()
        if frame.isNull():return
        small=frame.scaledToWidth(max(2,min(800,self.width())),Qt.TransformationMode.SmoothTransformation).convertToFormat(QImage.Format.Format_RGB888)
        raw=np.frombuffer(small.constBits(),np.uint8,count=small.sizeInBytes()).reshape(small.height(),small.bytesPerLine())[:,:small.width()*3].reshape(small.height(),small.width(),3)
        for panel in (self.mode_dock,self.nav_dock):
            panel.sample(raw,small.width()/max(1,self.width()),small.height()/max(1,self.height()))

    def cloud_shape(self):
        if not self.model:return np.empty((0,4))
        m=self.model
        if self.mode=="ribbon":parts=[(m.ribbon,None)]
        elif self.mode=="surface":parts=[(m.surface,None)]
        elif self.mode=="hybrid":parts=[(m.ribbon,0),(m.surface,1),(m.surface,2)]
        else:parts=[(m.atoms,None)]
        samples=[]
        for mesh,group in parts:
            if not len(mesh):continue
            subset=mesh[::max(1,len(mesh)//5000)]
            mask=np.asarray(self.visible)[subset[:,6].astype(int)]
            if group is not None:mask&=subset[:,6]==group
            if mask.any():samples.append(subset[mask])
        if not samples:return np.empty((0,4))
        data=np.vstack(samples);pos=self.project(data[:,:3]);size=max(1,min(self.width(),self.height()))
        pos[:,0]=(pos[:,0]-self.width()/2)/size;pos[:,1]=(pos[:,1]-self.height()/2)/size
        pos[:,2]=pos[:,2]/max(m.radius*2,1)
        return sample_shape(pos,data[:,6])

    def capture_scene(self):
        if not self.gpu.ready:return self.software_layer()
        self.gpu.remember();return QImage()

    def begin_scene(self):
        if self.model:self.motion.begin(self.cloud_shape(),None,self.capture_scene())

    def detail_transition(self):
        if self.model and not (self.motion.active and not self.motion.detail):
            pts=self.cloud_shape();self.motion.begin(pts,pts,detail=True)

    def software_layer(self):
        if not self.model:return QImage()
        key=(id(self.model),self.mode,tuple(self.visible),self.contacts,self.matrix.tobytes(),
             self.pan.tobytes(),self.zoom_factor,self.width(),self.height(),self.devicePixelRatioF())
        if key!=self.soft_key:
            dpr=self.devicePixelRatioF()
            self.soft_image=QImage(max(1,round(self.width()*dpr)),max(1,round(self.height()*dpr)),QImage.Format.Format_ARGB32_Premultiplied)
            self.soft_image.setDevicePixelRatio(dpr);self.soft_image.fill(Qt.GlobalColor.transparent)
            q=QPainter(self.soft_image);q.setRenderHint(QPainter.RenderHint.Antialiasing);self.software(q);q.end();self.soft_key=key
        return self.soft_image

    def paint_sky(self,p):
        p.fillRect(self.rect(),QColor(PAPER))
        grad=QRadialGradient(QPointF(self.width()*.46,self.height()*.40),max(1,self.width()*.62))
        grad.setColorAt(0,QColor("#243847"));grad.setColorAt(1,QColor("#101a2a"));p.fillRect(self.rect(),grad)

    def set_model(self,m):
        self.model=m;self.selected=None;self.visible=[True]*3;self.contacts=False;self.loading="";self.reset()
        shape=self.cloud_shape()
        if self.motion.active and self.motion.pending:self.motion.target(shape)
        else:self.motion.begin(np.empty((0,4)),shape)

    def reset(self):
        if not self.model:return
        self.center=self.model.center.copy()
        if self.model.kind=='local':
            eye=unit(np.array([.64,.74,-.23]));up=unit(np.array([-.76,.52,-.40]))
        else:
            eye=unit(np.array([1.,.16,.10]));up=unit(np.array([-.13,.91,-.38]))
        right=unit(np.cross(up,eye));up=unit(np.cross(eye,right))
        self.matrix=np.array([right,up,eye]);self.pan=np.zeros(2);self.zoom_factor=1.;self.redraw();self.cameraChanged.emit()

    def offset(self):return (self.width()*.51+self.pan[0],self.height()*.49+self.pan[1])
    def scale(self):return min(self.width()*.425,self.height()*.395)/max(1,self.model.radius if self.model else 1)*self.zoom_factor
    def project(self,xyz):
        r=(np.asarray(xyz)-self.center)@self.matrix.T
        return np.stack((r[...,0]*self.scale()+self.offset()[0],-r[...,1]*self.scale()+self.offset()[1],r[...,2]),axis=-1)

    def set_mode(self,mode):
        if mode==self.mode:return
        src=self.cloud_shape();frame=self.capture_scene();pending=self.motion.active and self.motion.pending
        self.mode=mode
        if not pending:self.motion.begin(src,self.cloud_shape(),frame)
        self.redraw()

    def set_layer(self,index,visible):
        src=self.cloud_shape();self.visible[index]=visible
        if not (self.motion.active and self.motion.pending):self.motion.begin(src,self.cloud_shape(),detail=True)
        self.redraw()

    def toggle_spin(self,on):
        self.auto=on;self.last_turn=time.perf_counter()
        if on and self.isVisible():self.spin.start()
        else:self.spin.stop()

    def hideEvent(self,event):self.spin.stop()
    def showEvent(self,event):
        if self.auto:self.spin.start()
        self.redraw()

    def turn(self):
        now=time.perf_counter();dt=min(.06,now-self.last_turn);self.last_turn=now
        self.matrix=Rotation.from_rotvec([0,.15*dt,0]).as_matrix()@self.matrix;self.redraw()

    def zoom(self,k):self.zoom_factor=float(np.clip(self.zoom_factor*k,.22,9));self.redraw();self.cameraChanged.emit()
    def wheelEvent(self,e):self.zoom(1.15**(e.angleDelta().y()/120));e.accept()
    def mousePressEvent(self,e):
        self.setFocus();self.track=e.position();self.start=e.position();self.button=e.button()
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
    def mouseMoveEvent(self,e):
        if self.track is None:return
        d=e.position()-self.track;self.track=e.position()
        if self.button==Qt.MouseButton.RightButton or e.modifiers()&Qt.KeyboardModifier.ShiftModifier:self.pan+=np.array([d.x(),d.y()])
        else:self.matrix=Rotation.from_rotvec([d.y()*.008,d.x()*.008,0]).as_matrix()@self.matrix
        self.redraw()
    def mouseReleaseEvent(self,e):
        if self.track is not None and (e.position()-self.start).manhattanLength()<5 and self.button==Qt.MouseButton.LeftButton:self.pick(e.position())
        self.track=None;self.unsetCursor()
    def mouseDoubleClickEvent(self,e):self.reset()
    def pick(self,point):
        if not self.model:return
        p=self.project(self.model.ca);d=np.sum((p[:,:2]-[point.x(),point.y()])**2,axis=1)
        ids=np.where((d<130)&np.asarray(self.visible)[self.model.cg])[0]
        if len(ids):
            ids=ids[np.argsort(d[ids]-.02*p[ids,2])]
            self.select(self.model.residues[ids[0]])
    def select(self,r):
        self.selected=r;self.picked.emit(r);self.redraw()

    def paint_hud(self,p):
        w,h=self.width(),self.height();ink=QColor(INK)
        soft=QColor("#acc4d4");faint=QColor("#4b6478")
        if not self.gpu.ready:
            self.paint_sky(p)
            if self.model:
                p.save();p.setOpacity(self.motion.geometry_opacity());p.drawImage(QPointF(0,0),self.software_layer());p.restore()
            self.motion.draw(p,self.rect())
        def line(a,b,c=faint,width=1):
            p.setPen(QPen(c,width));p.drawLine(QPointF(*a),QPointF(*b))
        def text(x,y,s,f,c=ink):
            p.setPen(c);p.setFont(f);p.drawText(QPointF(x,y),s)
        # Paint four small corners on the existing HUD. A native window region
        # would force Windows to recompose the full OpenGL surface on every swap.
        for x,y,sx,sy,color in ((0,0,1,1,"#d3e8e9"),(w,0,-1,1,"#dbe5f0"),(0,h,1,-1,"#efece7"),(w,h,-1,-1,"#e1dfec")):
            p.save();p.translate(x,y);p.scale(sx,sy)
            corner=QPainterPath();corner.moveTo(0,0);corner.lineTo(14,0);corner.quadTo(0,0,0,14);corner.closeSubpath()
            p.fillPath(corner,QColor(color));p.restore()
        for x,y,sx,sy in [(12,12,1,1),(w-12,12,-1,1),(12,h-12,1,-1),(w-12,h-12,-1,-1)]:
            line((x,y),(x+sx*8,y));line((x,y),(x,y+sy*8))
        if not self.model:
            text(27,58,self.loading,font("Microsoft YaHei UI",16));return
        m=self.model
        text(26,32,{"assembly":"完整组装模型","local":"局部界面模型","crystal":"实验晶体坐标","prediction":"候选预测模型"}.get(m.kind,"模型"),font("Microsoft YaHei UI",12),soft)
        text(23,84,m.label.replace("-","–"),font("Georgia",49,QFont.Weight.Normal,True))
        if not self.loading and self.labels and self.zoom_factor<1.8 and self.width()>430 and (not self.motion.active or self.motion.detail):
            self.callouts(p)
        if self.selected is not None:
            pos=self.project(self.selected['ca']);x,y=pos[:2];p.setBrush(Qt.BrushStyle.NoBrush);p.setPen(QPen(QColor("#f6cb47"),2));p.drawEllipse(QPointF(x,y),8,8)
            text(x+12,y-7,f"{self.selected['chain']} · {self.selected['name']} {self.selected['index']}",font("Consolas",12))
        length=10 if self.scale()>1.1 else 20;span=length*self.scale();x,y=27,h-28
        line((x,y),(x+span,y),soft);line((x,y-3),(x,y+2),soft);line((x+span,y-3),(x+span,y+2),soft)
        text(x,y-7,f"{length} Å",font("Consolas",11),soft)
        axes_col=["#f5b399","#94d7b9","#9fc7fa"];origin=np.array([w-46,h-37])
        for i in np.argsort(self.matrix[2]):
            vec=np.array([self.matrix[0,i],-self.matrix[1,i]])
            end=origin+vec*16; line(origin,end,QColor(axes_col[i]),1.2)
            if np.linalg.norm(vec)>.36:text(*(origin+vec*24+[-3,4]),"XYZ"[i],font("Consolas",10),QColor(axes_col[i]))
        if self.loading:text(26,h-56,self.loading,font("Microsoft YaHei UI",12),soft)

    def callouts(self,p):
        for i,g in enumerate("AB"):
            if not self.visible[i]:continue
            sign=-1 if i==0 else 1
            pts=self.project(self.model.ca[self.model.cg==i])
            if not len(pts):continue
            pt=pts[np.argmax(sign*pts[:,0]+.35*pts[:,2])]
            x,y=pt[:2];w,h=self.width(),self.height()
            if not (20<x<w-20 and 35<y<h-30):continue
            end_x=np.clip(x+sign*72,62,w-65);end_y=np.clip(y+(-23 if i==0 else 23),105,h-55)
            elbow=end_x-sign*28;col=QColor("#93c3ff" if i==0 else "#ffb284")
            line=QColor(col);line.setAlpha(170);p.setPen(QPen(line,1));p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolyline(QPolygonF([QPointF(x,y),QPointF(elbow,end_y),QPointF(end_x,end_y)]))
            p.setBrush(col);p.setPen(Qt.PenStyle.NoPen);p.drawEllipse(QPointF(x,y),2.4,2.4)
            p.setPen(col);p.setFont(font("Microsoft YaHei UI",11,QFont.Weight.DemiBold))
            label=f"组分 {g}";p.drawText(QRectF(end_x-45 if sign<0 else end_x+3,end_y-18,43,17),Qt.AlignmentFlag.AlignCenter,label)

    def software(self,p):
        # Native painter fallback uses the atoms and backbone at their projected XYZ positions.
        m=self.model
        if self.mode in ('surface','hybrid','balls'):
            atoms=m.atoms;mask=np.asarray(self.visible)[atoms[:,6].astype(int)]
            if self.mode=='hybrid':mask&=(atoms[:,6]!=0)
            atoms=atoms[mask]
            xyz=atoms[:,:3]
            pts=self.project(xyz); order=np.argsort(pts[:,2]);p.setPen(Qt.PenStyle.NoPen)
            rad=self.scale()*(1.67 if self.mode in ('surface','hybrid') else .62 if self.mode=='balls' else .30)
            colors=[QColor(BLUE),QColor(ORANGE),QColor("#839391")]
            for j in order:
                x,y,z=pts[j];c=colors[int(atoms[j,6])].lighter(int(88+34*(z/m.radius+.65)))
                p.setBrush(c);p.drawEllipse(QPointF(x,y),max(.8,rad),max(.8,rad))
        if self.mode in ('ribbon','hybrid'):
            for chain,(g,rs) in m.chains.items():
                if not self.visible[GROUPS[g]] or self.mode=='hybrid' and g!='A':continue
                pts=self.project(np.array([r['ca'] for r in rs]));p.setPen(QPen(QColor(BLUE if g=='A' else ORANGE),max(2,self.scale()*.84)));p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolyline(QPolygonF([QPointF(x,y) for x,y,z in pts]))
        if self.contacts and len(m.contact) and all(self.visible[:2]):
            pts=self.project(m.contact[:,:3]);p.setPen(QPen(QColor("#718263"),1))
            for a,b in zip(pts[::2],pts[1::2]):p.drawLine(QPointF(*a[:2]),QPointF(*b[:2]))
