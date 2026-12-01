"""One native GL draw for an entire coordinate-driven transition."""
import time

import numpy as np
from PySide6.QtGui import QVector2D
from PySide6.QtOpenGL import QOpenGLBuffer


VERTEX = """#version 130
in vec4 pos;
in vec4 normal;
in vec4 meta;
uniform vec2 logicalSize;
uniform float progress, holdPhase, holding, particleAlpha;
out vec2 local;
out vec3 ink;
out float stretch;
out float opacity;

vec3 positionAt(float t) {
    float e=smoothstep(0.,1.,(t-.19*meta.w)/.81);
    vec3 pt=mix(pos.xyz,normal.xyz,e)+sin(3.141593*e)*meta.xyz;
    return pt+holding*sin(holdPhase+meta.w*10.)*meta.xyz*.042;
}
void main() {
    int ci=gl_VertexID%6;
    vec2 corner=vec2(ci==1 || ci==2 || ci==4 ? 1. : -1.,
                     ci==2 || ci==4 || ci==5 ? 1. : -1.);
    vec3 pt=positionAt(progress);
    float scale=min(logicalSize.x,logicalSize.y);
    vec2 velocity=(pt.xy-positionAt(max(0.,progress-.018)).xy)*scale;
    float len=length(velocity);
    vec2 along=len>.01 ? velocity/len : vec2(1.,0.);
    vec2 across=vec2(-along.y,along.x);
    float depth=clamp((pt.z+.6)*.85,0.,1.);
    float radius=.86+depth*1.26;
    float trail=min(7.,len)*(.28+.72*meta.w);
    stretch=1.+trail/radius*.5;
    vec2 pixel=logicalSize*.5+pt.xy*scale-along*trail*.5;
    pixel+=along*corner.x*radius*stretch*1.58+across*corner.y*radius*1.58;
    gl_Position=vec4(pixel.x*2./logicalSize.x-1.,1.-pixel.y*2./logicalSize.y,0.,1.);
    local=corner*1.58;
    float e=smoothstep(0.,1.,(progress-.19*meta.w)/.81);
    float group=e<.5 ? pos.w : normal.w;
    ink=group<.5 ? vec3(.43,.72,1.) : group<1.5 ? vec3(1.,.64,.37) : vec3(.49,.84,.86);
    opacity=(.40+.58*depth)*particleAlpha;
}"""

FRAGMENT = """#version 130
in vec2 local; in vec3 ink; in float stretch; in float opacity; out vec4 frag;
void main() {
    float distance=length(local);
    float core=1.-smoothstep(.42,1.,distance);
    float glow=.19*(1.-smoothstep(.75,1.56,distance));
    float light=(1.-smoothstep(.05,.85,length((local-vec2(.19,-.21))*vec2(stretch,1.))))*.53;
    frag=vec4(mix(ink,vec3(.95,1.,1.),light),opacity*(core+glow));
}"""


class ParticlePass:
    def __init__(self, program):
        self.program=program
        self.buffer=QOpenGLBuffer()
        self.buffer.create()
        self.revision=-1
        self.count=0

    def draw(self, functions, motion, width, height):
        if not motion.active or not len(motion.from_shape):
            return
        f=functions
        p=self.program
        self.buffer.bind()
        if self.revision != motion.revision:
            vertices=np.column_stack((motion.from_shape,motion.to_shape,motion.displacement,motion.seed)).astype(np.float32)
            raw=np.repeat(vertices,6,axis=0).tobytes()
            self.buffer.allocate(raw,len(raw))
            self.count=len(vertices)*6
            self.revision=motion.revision
        p.bind()
        for index in range(3):
            p.enableAttributeArray(index)
            p.setAttributeBuffer(index,0x1406,index*16,4,48)
        p.setUniformValue("logicalSize",QVector2D(width,height))
        for name,value in (("progress",motion.progress),("particleAlpha",motion.opacity()),
                           ("holdPhase",(time.perf_counter()-motion.start)*3),
                           ("holding",float(motion.pending and motion.progress>=.425))):
            f.glUniform1f(p.uniformLocation(name),value)
        f.glEnable(0x0BE2)
        f.glBlendFunc(0x0302,0x0303)
        f.glDrawArrays(0x0004,0,self.count)
        f.glDisable(0x0BE2)
        for index in range(3):
            p.disableAttributeArray(index)
        self.buffer.release()
        p.release()
