"""Light desktop surfaces and the optical material used by native controls."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout, QWidget


def paint_desktop(widget):
    p = QPainter(widget)
    r = QRectF(widget.rect())
    g = QLinearGradient(r.topLeft(), r.bottomRight())
    g.setColorAt(0, QColor("#cce7e5"))
    g.setColorAt(.43, QColor("#e2eaf3"))
    g.setColorAt(1, QColor("#dcd9eb"))
    p.fillRect(r, g)
    for x, y, radius, color in ((.13, .90, .61, "#f9ece0"), (.89, .14, .46, "#d0ccea"),
                                 (.42, .02, .41, "#f2fcfa")):
        light = QRadialGradient(QPointF(r.width()*x, r.height()*y), max(1, r.width()*radius))
        c = QColor(color)
        light.setColorAt(0, c)
        c.setAlpha(0)
        light.setColorAt(1, c)
        p.fillRect(r, light)
    p.end()


class Desktop(QWidget):
    def paintEvent(self, event):
        paint_desktop(self)


class GlassDialog(QDialog):
    def paintEvent(self, event):
        paint_desktop(self)


def material(p, rect, radius, style="pearl", hover=0., light=.32, pressed=False):
    """Paint depth, transmitted color and a curved specular rim at logical DPI."""
    r = QRectF(rect)
    if pressed:
        r.adjust(.9, 1.0, -.9, 0)
    front = style in ("ocean", "selected")
    dark = style == "ocean"
    g = QLinearGradient(r.topLeft(), QPointF(r.right()*.28+r.left()*.72, r.bottom()))
    stops = {
        "ocean": [(0,"#458a9a",255),(.38,"#267486",255),(1,"#22526d",255)],
        "selected": [(0,"#eefcff",240),(.45,"#cee8ef",225),(1,"#b4d4e3",225)],
        "frost": [(0,"#ffffff",76),(.53,"#e1f3fc",41),(1,"#b5cde7",61)],
        "rim": [(0,"#ffffff",109),(.46,"#f6fbff",28),(1,"#c2d8e3",57)],
        "pearl": [(0,"#ffffff",191),(.48,"#f2f8fe",114),(1,"#d5e6ec",167)],
        "muted": [(0,"#eff5f5",105),(.55,"#f0f4f6",74),(1,"#dbe5ea",91)],
        "card": [(0,"#ffffff",190),(.39,"#f7fbff",142),(1,"#eef3fb",130)],
        "bar": [(0,"#ffffff",205),(.46,"#f4fcfc",166),(1,"#e1e7f3",176)],
    }[style]
    for pos, hex_color, opacity in stops:
        c = QColor(hex_color)
        c.setAlpha(min(255, opacity+int(hover*20)))
        g.setColorAt(pos,c)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(34, 59, 84, 26 if front else 16))
    p.drawRoundedRect(r.translated(0,1.4),radius,radius)
    p.setBrush(g)
    edge = QLinearGradient(r.topLeft(), r.bottomRight())
    edge.setColorAt(0,QColor(255,255,255,242))
    edge.setColorAt(.41,QColor(244,255,255,200))
    edge.setColorAt(.76,QColor(114,151,175,125 if front else 88))
    edge.setColorAt(1,QColor(255,255,255,213))
    p.setPen(QPen(edge,1.12))
    p.drawRoundedRect(r,radius,radius)
    inn = r.adjusted(1.5,1.4,-1.5,-1.5)
    sheen = QLinearGradient(inn.topLeft(),inn.bottomLeft())
    sheen.setColorAt(0,QColor(255,255,255,103 if dark else 143))
    sheen.setColorAt(.30,QColor(255,255,255,12))
    sheen.setColorAt(.74,QColor(180,223,241,6))
    sheen.setColorAt(1,QColor(188,218,239,62))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(sheen,.85))
    p.drawRoundedRect(inn,max(2,radius-1.4),max(2,radius-1.4))
    # The travelling highlight follows the pointer while the edge stays still.
    shine = QLinearGradient(r.topLeft(),r.topRight())
    for at,alpha in ((0,0),(max(.001,light-.15),7),(light,110+round(hover*130)),
                     (min(.999,light+.18),9),(1,0)):
        shine.setColorAt(at,QColor(255,255,255,alpha))
    p.setPen(QPen(shine,1.22))
    p.drawLine(QPointF(r.left()+radius,r.top()+1),QPointF(r.right()-radius,r.top()+1))


class GlassCard(QWidget):
    def __init__(self, tone="card"):
        super().__init__()
        self.tone = tone
        self.setAutoFillBackground(False)
    def paintEvent(self, event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        material(p,QRectF(self.rect()).adjusted(1.2,1,-1.2,-2.8),17,self.tone)
        p.end()


def card(vertical=True,margins=(16,13,16,14),gap=7,tone="card"):
    widget=GlassCard(tone)
    layout=QVBoxLayout(widget) if vertical else QHBoxLayout(widget)
    layout.setContentsMargins(*margins)
    layout.setSpacing(gap)
    return widget,layout
