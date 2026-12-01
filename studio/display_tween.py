"""Drive native Qt interpolation at the refresh rate of the control's screen."""
import time

from PySide6.QtCore import Qt, QTimer, QVariantAnimation


def interval(widget):
    screen = widget.screen()
    hz = screen.refreshRate() if screen is not None else 60
    return max(7, round(1000/max(60, min(hz, 144))))


class DisplayTween(QVariantAnimation):
    def __init__(self, parent):
        super().__init__(parent)
        self.clock=QTimer(self)
        self.clock.setTimerType(Qt.TimerType.PreciseTimer)
        self.clock.timeout.connect(self.step)

    def start(self):
        self.clock.stop()
        self.started=time.perf_counter()
        self.setCurrentTime(0)
        self.clock.start(interval(self.parent()))

    def stop(self):
        self.clock.stop()

    def step(self):
        elapsed=round((time.perf_counter()-self.started)*1000)
        self.setCurrentTime(min(elapsed,self.duration()))
        if elapsed>=self.duration():
            self.clock.stop()
            self.finished.emit()
