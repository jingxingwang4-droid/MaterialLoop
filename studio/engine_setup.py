"""Prepare a CPU or GPU engine from the native design dialog."""
import ctypes
import os
from pathlib import Path
import sys

from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings
from PySide6.QtWidgets import QDialog, QFileDialog, QLabel, QPlainTextEdit, QVBoxLayout, QHBoxLayout
from widgets import button


def available(engine, cpu):
    if not (engine / "python/python.exe").is_file() or not (engine / "desktop_inference.py").is_file():
        return False
    weight = engine / ".tools/ProteinMPNN/vanilla_model_weights/v_48_020.pt"
    if not weight.is_file():
        return False
    if (engine / "install.py").is_file():
        if not (engine / ".ready-gpu").is_file() and not (cpu and (engine / ".ready-cpu").is_file()):
            return False
    return cpu or (engine / "models/boltz/boltz2_conf.ckpt").is_file() and (
        engine / "models/protocycle/model.safetensors.index.json").is_file()


def default_engine(bundle):
    saved = QSettings("MaterialLoop", "Studio").value("inference/engine", "")
    if saved and (Path(saved) / "desktop_inference.py").is_file():
        return Path(saved)
    return bundle / "engine"


class EngineSetup(QDialog):
    def __init__(self, planner, cpu):
        super().__init__(planner)
        self.planner, self.cpu = planner, cpu
        self.setWindowTitle("准备本地计算环境")
        self.resize(570, 350)
        layout = QVBoxLayout(self)
        self.status = QLabel("首次 CPU 设计需要下载 PyTorch 和 ProteinMPNN 权重。" if cpu else
                             "首次 GPU 设计需要下载 CUDA 运行依赖和约 16.3 GiB 模型文件。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(240)
        layout.addWidget(self.log)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        self.choose = button("使用已有引擎", self.use_existing, "TextButton")
        self.start = button("下载并准备", self.download, "Primary")
        self.close_button = button("关闭", self.reject, "TextButton")
        for control in (self.choose, self.start, self.close_button):
            bar.addWidget(control)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read)
        self.process.finished.connect(self.install_finished)
        self.process.errorOccurred.connect(lambda _: self.status.setText(self.process.errorString()))

    def use_existing(self):
        value = QFileDialog.getExistingDirectory(self, "选择已有的 engine 文件夹")
        if not value:
            return
        engine = Path(value)
        if not available(engine, self.cpu):
            self.status.setText("这个目录缺少当前模式的运行时或模型文件，请选择完整的 engine 文件夹。")
            return
        self.planner.w.project.engine = engine
        QSettings("MaterialLoop", "Studio").setValue("inference/engine", str(engine))
        self.accept()

    def download(self):
        engine = self.planner.w.project.engine
        python = engine / "python/python.exe"
        installer = engine / "install.py"
        if not python.is_file() or not installer.is_file():
            self.status.setText("请完整解压 Windows 程序包，或选择已有的计算引擎。")
            return
        env = QProcessEnvironment.systemEnvironment()
        for key in env.keys():
            if key.upper().startswith(("_PYI", "PYINSTALLER", "PYTHON", "QT_", "CONDA", "VIRTUAL_ENV")):
                env.remove(key)
        env.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(engine))
        frozen = os.name == "nt" and getattr(sys, "frozen", False)
        if frozen:
            ctypes.windll.kernel32.SetDllDirectoryW(None)
        try:
            self.process.start(str(python), ["-B", "-u", "-X", "utf8", str(installer), "cpu" if self.cpu else "gpu"])
            started = self.process.waitForStarted(3000)
        finally:
            if frozen:
                ctypes.windll.kernel32.SetDllDirectoryW(sys._MEIPASS)
        if started:
            self.status.setText("正在准备本地计算环境。大文件下载中断后可重试。")
            self.start.setEnabled(False)
            self.choose.setEnabled(False)
            self.close_button.setEnabled(False)

    def read(self):
        chunk = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace").rstrip()
        if chunk:
            self.log.appendPlainText(chunk)

    def install_finished(self, code, _status):
        self.read()
        self.status.setText("计算环境已就绪。返回后点击「开始设计」。" if code == 0 else "安装未完成，可查看上方日志并重试。")
        self.start.setEnabled(code != 0)
        self.choose.setEnabled(True)
        self.close_button.setEnabled(True)

    def reject(self):
        if self.process.state() == QProcess.ProcessState.NotRunning:
            super().reject()
