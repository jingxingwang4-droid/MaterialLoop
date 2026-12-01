"""Freeze a windowed GUI independently from the portable model interpreter."""
from pathlib import Path
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/".pack"
OUT=ROOT/"发布/MaterialLoop Studio"
runtime=ROOT/"runtime"
gallery=BUILD/"gallery" if (BUILD/"gallery").is_dir() else ROOT/"gallery"
environment = os.environ.copy()
if runtime.is_dir():
    paths = [str(runtime), environment.get("PYTHONPATH", "")]
    environment["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
opts=[sys.executable,"-m","PyInstaller","--noconfirm","--onefile","--windowed","--noupx",
      "--name","MaterialLoop Studio","--icon",str(ROOT/"assets/studio.ico"),
      "--workpath",str(BUILD/"freeze"),"--specpath",str(BUILD),"--distpath",str(OUT),
      "--add-data",str(ROOT/"assets")+";assets",
      "--add-data",str(gallery)+";gallery",
      "--collect-data","skimage","--hidden-import","skimage.measure._marching_cubes_lewiner_cy",
      "--hidden-import","skimage.measure._marching_cubes_lewiner_luts"]
if runtime.is_dir():opts.extend(["--paths",str(runtime)])
for mod in ("torch","pandas","matplotlib","IPython","sphinx","pytest","vispy","cv2","PyQt5","PyQt6","tkinter","PySide6.QtWebEngineCore"):
    opts.extend(["--exclude-module",mod])
opts.append(str(ROOT/"native_studio.py"))
subprocess.run(opts,cwd=ROOT,env=environment,check=True)
