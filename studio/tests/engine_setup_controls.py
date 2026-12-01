"""Exercise QDialog's native accept/reject paths for first-use engine setup."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QWidget
from engine_setup import EngineSetup
from native_studio import application, configure


def main():
    configure(False)
    app = application()
    parent = QWidget()
    parent.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    parent.show()
    with TemporaryDirectory() as folder:
        existing = Path(folder) / "engine"
        for rel in ("python/python.exe", "desktop_inference.py", ".tools/ProteinMPNN/vanilla_model_weights/v_48_020.pt"):
            path = existing / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        parent.w = SimpleNamespace(project=SimpleNamespace(engine=Path(folder) / "empty"))
        dialog = EngineSetup(parent, True)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        QTimer.singleShot(0, dialog.reject)
        assert dialog.exec() == QDialog.DialogCode.Rejected
        assert parent.isVisible()
        dialog = EngineSetup(parent, True)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        with patch("engine_setup.QFileDialog.getExistingDirectory", return_value=str(existing)), patch("engine_setup.QSettings") as prefs:
            QTimer.singleShot(0, dialog.use_existing)
            assert dialog.exec() == QDialog.DialogCode.Accepted
            assert parent.w.project.engine == existing
            prefs.return_value.setValue.assert_called_once_with("inference/engine", str(existing))
    parent.close()
    app.processEvents()


if __name__ == "__main__":
    main()
