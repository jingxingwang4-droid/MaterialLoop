"""Measure native Qt swap intervals while the user-facing particle transition runs."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if "--baseline-exe" in sys.argv:
    # Load our previous shipped GUI's Python modules in the same Qt runtime so
    # both measurements can see frameSwapped without recording the screen.
    import importlib.abc
    import importlib.util
    import marshal
    from PyInstaller.archive.readers import CArchiveReader
    exe=CArchiveReader(sys.argv[sys.argv.index("--baseline-exe")+1])
    previous=exe.open_embedded_archive("PYZ.pyz")
    class PreviousGui(importlib.abc.MetaPathFinder,importlib.abc.Loader):
        modules={"native_studio","atlas_view","visual_effects","widgets","design_dialog","native_panels","molecule","structures"}
        def find_spec(self,fullname,path=None,target=None):
            if fullname in self.modules:return importlib.util.spec_from_loader(fullname,self)
        def exec_module(self,module):
            name=module.__name__
            module.__file__=str(ROOT/(name+".py"))
            code=marshal.loads(exe.extract(name)) if name=="native_studio" else previous.extract(name)
            exec(code,module.__dict__)
    sys.meta_path.insert(0,PreviousGui())
from native_studio import GALLERY, Window, application, configure, QTimer, Qt


def main():
    configure()
    app = application()
    window = Window(GALLERY, ROOT / ".pack" / "pacing-workspace")
    window.view.setFixedSize(959,577)
    window.resize(1250,790)
    window.show()
    view = window.view
    steps = [("ribbon", lambda: window.set_mode("ribbon")),
             ("surface", lambda: window.set_mode("surface")),
             ("change_assembly", lambda: window.open_scene("assembly.T33-17.1")),
             ("change_local", lambda: window.open_scene("local.T33-17.1")),
             ("balls", lambda: window.set_mode("balls")),
             ("hybrid", lambda: window.set_mode("hybrid"))]
    results = {}
    frames = []
    poses = []
    ticks = []
    swaps = []
    active = None
    deadline = time.monotonic() + 55

    def swapped():
        if active and view.motion.active:
            now=time.perf_counter()
            swaps.append(now)
            pose=getattr(view.gpu,"presented_pose",view.motion.progress)
            if poses and pose==poses[-1] and not (view.motion.pending and view.motion.progress==.43 and now-frames[-1]>.006):return
            poses.append(pose);frames.append(now)

    def advance():
        nonlocal active
        if time.monotonic() > deadline or (view.gpu.failure and not view.gpu.ready):
            print("Frame test failed", view.gpu.failure, active, flush=True)
            app.exit(1)
            return
        if not window.scene_id or view.motion.active or window.geom is not None:
            return
        if active:
            dt = np.diff(frames) * 1000
            if len(dt) < 3:
                print("Insufficient frames", active, len(dt), flush=True)
                app.exit(2)
                return
            results[active] = dict(frames=len(frames), compositor_swaps=len(swaps), timeline_ticks=len(ticks), median_ms=round(float(np.median(dt)), 2),
                                   p95_ms=round(float(np.percentile(dt, 95)), 2),
                                   maximum_ms=round(float(dt.max()), 2),
                                   delivered_fps=round(float(1000/dt.mean()), 1))
            active = None
        if steps:
            active, run = steps.pop(0)
            frames.clear();poses.clear();ticks.clear();swaps.clear()
            run()
        else:
            screen = window.screen()
            info = dict(screen_hz=screen.refreshRate(), viewport=[view.width(), view.height()],
                        pixel_ratio=view.devicePixelRatioF(), samples=results)
            dest = Path(sys.argv[1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(info, indent=2), encoding="utf-8")
            print(json.dumps(info), flush=True)
            timer.stop()
            window.close()
            app.quit()

    view.motion.timer.timeout.connect(lambda:ticks.append(time.perf_counter()) if active else None)
    view.gpu.frameSwapped.connect(swapped)
    timer = QTimer()
    timer.setInterval(45)
    timer.timeout.connect(advance)
    timer.start()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
