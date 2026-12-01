"""Exercise the native widgets, rendered pixels and exports against the attached catalog."""
import argparse
import pathlib
import sys
import tempfile
import time
from unittest.mock import patch

ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from native_studio import Window,configure,application,GALLERY,Qt,QFileDialog,QTimer,MODES
from PySide6.QtTest import QTest
from PySide6.QtGui import QImage
import numpy as np


def main():
    args=argparse.ArgumentParser();args.add_argument('--hardware',action='store_true');args.add_argument('--previews',action='store_true');opts=args.parse_args()
    configure(not opts.hardware);app=application();win=Window(GALLERY,ROOT/'.pack/control-test-work');win.resize(1360,815)
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen);win.show()
    def tick(n=.08):
        end=time.monotonic()+n
        while time.monotonic()<end:app.processEvents();time.sleep(.008)
    def until(fn):
        end=time.monotonic()+20
        while not fn() and time.monotonic()<end:tick(.045)
        assert fn(),"timed out waiting for the native view"
    def pixels():
        img=win.view.gpu.grabFramebuffer().convertToFormat(QImage.Format.Format_RGB888)
        rgb=np.frombuffer(img.constBits(),dtype=np.uint8,count=img.sizeInBytes()).reshape(img.height(),img.bytesPerLine())[:,:img.width()*3].reshape(img.height(),img.width(),3)
        return rgb[::3,::3].astype(int).copy()
    def preview(path):
        win.grab().scaledToWidth(1360,Qt.TransformationMode.SmoothTransformation).save(str(path))
    try:
        until(lambda:win.view.model is not None and not win.view.motion.active);assert win.view.gpu.ready,win.view.gpu.failure
        assert win.scene_id.startswith('assembly.') and len(win.view.model.chains)==24
        assert win.view.mode_dock.isVisible() and win.view.nav_dock.isVisible()
        print("Native window and coordinate loading passed")
        renders={}
        for name,_ in MODES:
            QTest.mouseClick(win.modebtn[name],Qt.MouseButton.LeftButton)
            until(lambda:not win.view.motion.active)
            tick();rgb=pixels()
            assert (rgb.max(2)-rgb.min(2)>70).sum()>1000,(name,'empty scene')
            assert rgb[2,2].max()<104 and rgb[2,2,2]>rgb[2,2,0]+12,(name,'dark cool stage')
            renders[name]=rgb
            if opts.previews and name=='hybrid':preview(ROOT/'preview.png')
        for name,image in renders.items():
            if name!='hybrid':assert np.abs(image-renders['hybrid']).mean()>1.4,name
        for row in win.groupchecks[:2]:QTest.mouseClick(row,Qt.MouseButton.LeftButton)
        until(lambda:not win.view.motion.active);tick();rgb=pixels();assert (rgb.max(2)-rgb.min(2)>62).sum()<10
        for row in win.groupchecks[:2]:QTest.mouseClick(row,Qt.MouseButton.LeftButton)
        win.scope.setCurrentIndex(win.scope.findData('local'));until(lambda:win.scene_id.startswith('local.'))
        m=win.view.model;assert len(m.chains)==6 and m.contact_count>0
        QTest.mouseClick(win.iface,Qt.MouseButton.LeftButton);assert win.view.contacts
        win.set_mode('ribbon');win.view.zoom(1.2);win.view.reset()
        win.measure();first,second=m.residues[:2];win.view.select(first);win.view.select(second)
        expected=float(np.linalg.norm(first['ca']-second['ca']));assert f'{expected:.2f}' in win.distance_label.text()
        print('Four representations, automatic transitions, layer visibility, contacts and C-alpha measurement passed')
        with tempfile.TemporaryDirectory() as folder:
            dest=pathlib.Path(folder)
            for name,method in [('view.png',win.export_png),('chain.fasta',win.export_fasta),('raw.pdb',win.export_coords)]:
                with patch.object(QFileDialog,'getSaveFileName',return_value=(str(dest/name),'')):method()
            assert (dest/'view.png').stat().st_size>15000
            assert (dest/'raw.pdb').read_bytes().startswith(b'ATOM')
            assert len(''.join((dest/'chain.fasta').read_text('utf-8-sig').splitlines()[1:]))==len(m.chains[win.chain.currentData()][1])
            for i in [1,2,3,4]:
                QTest.mouseClick(win.navbtn[i],Qt.MouseButton.LeftButton);assert win.stack.currentIndex()==i
            assert win.pages.output.toPlainText() if win.pages.loglist.count() else win.pages.output.placeholderText()
            win.go(2);win.pages.query.setText('nonmatching-123');assert win.pages.c_table.rowCount()==0
            win.pages.query.clear();assert win.pages.c_table.rowCount()==len(win.snapshot['candidates'])
            with patch.object(QFileDialog,'getSaveFileName',return_value=(str(dest/'c.csv'),'')):win.pages.c_export()
            assert 'candidate_id' in (dest/'c.csv').read_text('utf-8-sig')
            win.go(3);win.pages.crystals.selectRow(0);win.pages.crystal_scene();until(lambda:win.scene_id.startswith('crystal.'))
            assert win.view.model.chains
            pred=next((s for s in win.snapshot['scenes'] if s['kind']=='prediction'),None)
            if pred:win.open_scene(pred['id']);until(lambda:win.scene_id==pred['id'])
        count=len(win.jobs.list());QTimer.singleShot(120,lambda:app.activeModalWidget().reject());win.pages.tasks();assert len(win.jobs.list())==count
        print('Navigation, archive and prediction loading, live logs, task dialog, candidate filters and native file exports passed')
    finally:win.close();app.processEvents()


if __name__=='__main__':main()
