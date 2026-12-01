"""Record actual Qt/OpenGL frames and verify backdrop refraction and interruptible changes."""
from pathlib import Path
import sys
import time
import json
import argparse
import subprocess
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from native_studio import Window,configure,application,Qt,QTimer,GALLERY
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from design_dialog import DesignDialog


def rgb(image):
    im=image.convertToFormat(QImage.Format.Format_RGB888)
    return np.frombuffer(im.constBits(),np.uint8,count=im.sizeInBytes()).reshape(im.height(),im.bytesPerLine())[:,:im.width()*3].reshape(im.height(),im.width(),3).copy()


def main():
    out=ROOT/"发布/验收";out.mkdir(parents=True,exist_ok=True)
    configure();app=application();w=Window(GALLERY,ROOT/".pack/visual-test-workspace")
    w.resize(1220,770);w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen);w.show()
    def wait_for(fn,timeout=15):
        end=time.monotonic()+timeout
        while not fn() and time.monotonic()<end:app.processEvents();time.sleep(.008)
        assert fn()
    ap=argparse.ArgumentParser();ap.add_argument("--ffmpeg",type=Path);opt=ap.parse_args()
    def snap():
        return w.grab().toImage().scaledToWidth(1000,Qt.TransformationMode.SmoothTransformation)
    frames=[]
    def still(count):
        frame=Image.fromarray(rgb(snap()))
        frames.extend([frame]*count)
    def motion(capture_poster=False):
        anim=w.view.motion
        assert anim.active
        anim.timer.stop()
        if anim.pending:wait_for(lambda:not anim.pending)
        duration=max(2,round(60*anim.duration))
        for i in range(duration):
            anim.progress=i/duration
            w.view.animate_frame();app.processEvents()
            frame=Image.fromarray(rgb(snap()));frames.append(frame)
            if capture_poster and i==round(duration*.44):frame.save(out/"切换瞬间.png")
        anim.stop();w.view.animate_frame();app.processEvents()
    try:
        wait_for(lambda:w.scene_id and not w.view.motion.active and not w.view.mode_dock.texture.isNull())
        assert list(w.modebtn)==["hybrid","surface","ribbon","balls"]
        assert w.view.gpu.ready,w.view.gpu.failure
        w.grab().scaledToWidth(1400,Qt.TransformationMode.SmoothTransformation).save(str(out/"结构图谱.png"))
        still(16)
        QTest.mouseClick(w.modebtn["ribbon"],Qt.MouseButton.LeftButton);motion(True);still(9)
        initial=w.scene_id
        w.sources.setCurrentIndex(w.sources.findData("local.T33-17.1"));motion();still(9)
        w.scope.setCurrentIndex(w.scope.findData("local"));motion();still(24)
        assert w.scene_id=="local.T33-17.1" and len(w.view.model.chains)==6 and initial!=w.scene_id
        intervals=[round((i+1)*1000/60)-round(i*1000/60) for i in range(len(frames))]
        frames[0].save(out/"切换动效.webp",save_all=True,append_images=frames[1:],duration=intervals,
                       loop=0,quality=81,method=3)
        if opt.ffmpeg:
            width,height=frames[0].size
            args=[str(opt.ffmpeg),"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                  "-s",f"{width}x{height}","-framerate","60","-i","-","-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2",
                  "-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(out/"结构切换-60fps.mp4")]
            with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder:
                for frame in frames:encoder.stdin.write(frame.tobytes())
                encoder.stdin.close()
                if encoder.wait():raise RuntimeError("Preview encoder failed")
        w.view.sample_glass()
        before=rgb(w.view.mode_dock.texture)
        w.view.pan[1]+=w.view.height()*.38;w.view.zoom(1.65)
        w.view.sample_glass();after=rgb(w.view.mode_dock.texture)
        diff=float(np.abs(before.astype(float)-after).mean());assert diff>1.0,diff
        d=w.view.mode_dock.geometry().adjusted(-23,-40,23,10)
        w.view.grab(d).save(str(out/"玻璃折射.png"))
        # Change a pending, asynchronously loaded structure before it can finish.
        w.open_scene("crystal.8T6E");w.open_scene("assembly.T33-16.1")
        wait_for(lambda:w.scene_id=="assembly.T33-16.1" and not w.view.motion.active)
        count=w.view.motion.serial;w.go(2);assert w.page_fx.isVisible();w.go(0)
        assert w.view.motion.serial>count
        w.go(1);w.page_fx.hide();app.processEvents();w.grab().save(str(out/"Agent控制台.png"))
        dlg=DesignDialog(w);dlg.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen);dlg.show();app.processEvents()
        dlg.grab().save(str(out/"新建设计.png"));dlg.reject()
        (out/"视觉验收.json").write_text(json.dumps(dict(representations=list(w.modebtn),frames=len(frames),
            preview_sampling_fps=60,preview_sampling="fixed-time rendering in native application",glass_mean_pixel_delta=diff,
            switched_structures=["assembly.T33-16.1","assembly.T33-17.1","local.T33-17.1"],
            interrupted_to="assembly.T33-16.1"),indent=2),encoding="utf-8")
        print("Native effect frames",len(frames),"glass pixel response",round(diff,2),flush=True)
    finally:w.close();app.processEvents()


if __name__=="__main__":main()
